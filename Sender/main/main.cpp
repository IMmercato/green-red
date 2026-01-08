extern "C"
{
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "esp_camera.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_random.h"
#include "nvs_flash.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "esp_log.h"
#include "sdkconfig.h"
}

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "person_detect_model_data.h"

static const char *TAG = "MAIN";

// ESP-NOW receiver MAC address
uint8_t peer_mac[] = {0x44, 0x1D, 0x64, 0xF6, 0xD9, 0xF0};

// Camera pins for ESP32-S3-EYE
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 15
#define SIOD_GPIO_NUM 4
#define SIOC_GPIO_NUM 5
#define Y9_GPIO_NUM 16
#define Y8_GPIO_NUM 17
#define Y7_GPIO_NUM 18
#define Y6_GPIO_NUM 12
#define Y5_GPIO_NUM 10
#define Y4_GPIO_NUM 8
#define Y3_GPIO_NUM 9
#define Y2_GPIO_NUM 11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM 7
#define PCLK_GPIO_NUM 13

// TensorFlow Lite
constexpr int kTensorArenaSize = 135 * 1024;
static uint8_t *tensor_arena = nullptr;
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *input = nullptr;

// Game settings
#define MOVEMENT_THRESHOLD 0.2
#define PERSON_CONFIDENCE_MIN 0.5
#define DETECTION_COOLDOWN_MS 500
#define SCORE_HISTORY_SIZE 5

// Game state
bool game_active = false;
float score_history[SCORE_HISTORY_SIZE] = {0};
int score_index = 0;
int64_t last_detection_time = 0;
bool red_light = false;

// HTTP server handle
static httpd_handle_t stream_httpd = NULL;
static esp_netif_t *ap_netif = NULL;

// FIXED: Simple frame copying instead of shared reference
typedef struct
{
    uint8_t *data;
    size_t len;
    uint32_t frame_number;
    bool valid;
} frame_copy_t;

static frame_copy_t ai_frame = {NULL, 0, 0, false};
static frame_copy_t stream_frame = {NULL, 0, 0, false};
static SemaphoreHandle_t ai_mutex = NULL;
static SemaphoreHandle_t stream_mutex = NULL;
static volatile bool camera_running = true;
static volatile bool stream_active = false;

// Memory monitoring
void log_memory()
{
    ESP_LOGI(TAG, "Free heap: %u bytes, Free PSRAM: %u bytes",
             heap_caps_get_free_size(MALLOC_CAP_8BIT),
             heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

// Initialize camera
esp_err_t init_camera()
{
    ESP_LOGI(TAG, "Initializing camera");

    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 10000000;

    config.pixel_format = PIXFORMAT_GRAYSCALE;
    config.frame_size = FRAMESIZE_96X96;
    config.jpeg_quality = 12;
    config.fb_count = 2; // FIXED: Use 2 buffers for proper DMA
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK)
    {
        ESP_LOGE(TAG, "Camera init failed: 0x%x", err);
        return err;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (s != NULL)
    {
        s->set_vflip(s, 1);
        s->set_hmirror(s, 0);
        s->set_brightness(s, 1);
        s->set_contrast(s, 1);
    }

    // Warm up camera
    ESP_LOGI(TAG, "Warming up camera...");
    for (int i = 0; i < 5; i++)
    {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb)
            esp_camera_fb_return(fb);
        vTaskDelay(pdMS_TO_TICKS(100));
    }

    ESP_LOGI(TAG, "Camera initialized");
    return ESP_OK;
}

// Initialize TensorFlow Lite
bool init_tflite()
{
    ESP_LOGI(TAG, "Initializing TensorFlow Lite");

    tensor_arena = (uint8_t *)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);
    if (tensor_arena == nullptr)
    {
        ESP_LOGE(TAG, "Failed to allocate TFLite arena!");
        return false;
    }

    const tflite::Model *model = tflite::GetModel(g_person_detect_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION)
    {
        ESP_LOGE(TAG, "Model version mismatch!");
        return false;
    }

    static tflite::MicroMutableOpResolver<5> micro_op_resolver;
    micro_op_resolver.AddAveragePool2D();
    micro_op_resolver.AddConv2D();
    micro_op_resolver.AddDepthwiseConv2D();
    micro_op_resolver.AddReshape();
    micro_op_resolver.AddSoftmax();

    static tflite::MicroInterpreter static_interpreter(
        model, micro_op_resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk)
    {
        ESP_LOGE(TAG, "AllocateTensors() failed");
        return false;
    }

    input = interpreter->input(0);
    ESP_LOGI(TAG, "TFLite initialized. Input: %d bytes", input->bytes);
    return true;
}

void espnow_send_cb(const uint8_t *mac_addr, esp_now_send_status_t status)
{
    if (status != ESP_NOW_SEND_SUCCESS)
    {
        ESP_LOGW(TAG, "ESP-NOW send failed");
    }
}

void send_command(const char *cmd)
{
    esp_err_t result = esp_now_send(peer_mac, (uint8_t *)cmd, strlen(cmd));
    if (result == ESP_OK)
    {
        ESP_LOGI(TAG, "Sent: %s", cmd);
    }
}

// Run inference
float run_person_detection(uint8_t *img_data, size_t len)
{
    if (!img_data)
        return 0.0f;

    int bytes_to_copy = (len < input->bytes) ? len : input->bytes;
    for (int i = 0; i < bytes_to_copy; i++)
    {
        input->data.int8[i] = img_data[i] - 128;
    }

    if (interpreter->Invoke() != kTfLiteOk)
    {
        return 0.0f;
    }

    TfLiteTensor *output = interpreter->output(0);
    int8_t person_score_int8 = output->data.int8[1];
    float person_score = (person_score_int8 + 128) / 255.0f;

    return person_score;
}

// New function: Send hit signal with flashing animation
void send_hit_signal() {
    ESP_LOGI(TAG, "🚨 PLAYER HIT! Sending HIT signal");
    send_command("HIT");
    
    // Store original light state
    bool was_red_light = red_light;
    
    // Temporarily disable game logic to prevent multiple hits
    bool was_game_active = game_active;
    game_active = false;
    
    // Flash lights for 3-5 seconds
    int flash_duration_ms = 3000 + (esp_random() % 2000); // Random 3-5 seconds
    int flash_start_time = esp_timer_get_time() / 1000;
    bool flash_state = true;
    
    ESP_LOGI(TAG, "Hit animation for %d ms", flash_duration_ms);
    
    while ((esp_timer_get_time() / 1000) - flash_start_time < flash_duration_ms) {
        // Toggle between red and green quickly
        if (flash_state) {
            send_command("OFF");  // Red on, Green off
        } else {
            send_command("ON");   // Green on, Red off
        }
        
        flash_state = !flash_state;
        vTaskDelay(pdMS_TO_TICKS(200)); // Fast flash (200ms per state)
    }
    
    // Restore original state
    if (was_red_light) {
        send_command("OFF"); // Back to red
    } else {
        send_command("ON");  // Back to green
    }
    
    game_active = was_game_active;
    ESP_LOGI(TAG, "Hit animation complete");
}

void process_game_logic(float person_score)
{
    if (!game_active)
        return;

    score_history[score_index] = person_score;
    score_index = (score_index + 1) % SCORE_HISTORY_SIZE;

    if (red_light && person_score > PERSON_CONFIDENCE_MIN)
    {
        float avg_change = 0;
        int valid_comparisons = 0;

        for (int i = 1; i < SCORE_HISTORY_SIZE; i++)
        {
            int prev_idx = (score_index - i - 1 + SCORE_HISTORY_SIZE) % SCORE_HISTORY_SIZE;
            int curr_idx = (score_index - i + SCORE_HISTORY_SIZE) % SCORE_HISTORY_SIZE;

            if (score_history[prev_idx] > 0.1 && score_history[curr_idx] > 0.1)
            {
                avg_change += fabsf(score_history[curr_idx] - score_history[prev_idx]);
                valid_comparisons++;
            }
        }

        if (valid_comparisons > 0)
            avg_change /= valid_comparisons;

        int64_t current_time = esp_timer_get_time() / 1000;
        bool cooldown_passed = (current_time - last_detection_time) > DETECTION_COOLDOWN_MS;

        if (avg_change > MOVEMENT_THRESHOLD && cooldown_passed)
        {
            ESP_LOGI(TAG, "🚨 MOVEMENT DETECTED! Change: %.3f", avg_change);
            send_hit_signal();  // Changed from send_command("ON")
            last_detection_time = current_time;
        }
    }
}

void toggle_light()
{
    red_light = !red_light;
    ESP_LOGI(TAG, "Light: %s", red_light ? "RED" : "GREEN");

    if (red_light)
    {
        send_command("OFF");
    }
    else
    {
        send_command("ON");
        memset(score_history, 0, sizeof(score_history));
    }
}

// FIXED: Camera task - proper frame return
void camera_task(void *pvParameters)
{
    ESP_LOGI(TAG, "Camera task started");
    vTaskDelay(pdMS_TO_TICKS(500));

    uint32_t frame_count = 0;

    while (camera_running)
    {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb)
        {
            ESP_LOGW(TAG, "Camera capture failed");
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        frame_count++;

        // Copy to AI buffer (always)
        if (xSemaphoreTake(ai_mutex, pdMS_TO_TICKS(5)) == pdTRUE)
        {
            if (ai_frame.data == NULL)
            {
                ai_frame.data = (uint8_t *)heap_caps_malloc(fb->len, MALLOC_CAP_SPIRAM);
            }
            if (ai_frame.data != NULL)
            {
                memcpy(ai_frame.data, fb->buf, fb->len);
                ai_frame.len = fb->len;
                ai_frame.frame_number = frame_count;
                ai_frame.valid = true;
            }
            xSemaphoreGive(ai_mutex);
        }

        // Copy to stream buffer (only if streaming)
        if (stream_active)
        {
            if (xSemaphoreTake(stream_mutex, pdMS_TO_TICKS(5)) == pdTRUE)
            {
                if (stream_frame.data == NULL)
                {
                    stream_frame.data = (uint8_t *)heap_caps_malloc(fb->len, MALLOC_CAP_SPIRAM);
                }
                if (stream_frame.data != NULL)
                {
                    memcpy(stream_frame.data, fb->buf, fb->len);
                    stream_frame.len = fb->len;
                    stream_frame.frame_number = frame_count;
                    stream_frame.valid = true;
                }
                xSemaphoreGive(stream_mutex);
            }
        }

        // CRITICAL: Always return frame immediately
        esp_camera_fb_return(fb);

        vTaskDelay(pdMS_TO_TICKS(100));
    }

    vTaskDelete(NULL);
}

// AI task
void ai_task(void *pvParameters)
{
    ESP_LOGI(TAG, "AI task started");
    uint32_t last_processed_frame = 0;

    while (camera_running)
    {
        if (xSemaphoreTake(ai_mutex, pdMS_TO_TICKS(50)) == pdTRUE)
        {
            if (ai_frame.valid && ai_frame.frame_number != last_processed_frame)
            {
                uint8_t *data = ai_frame.data;
                size_t len = ai_frame.len;
                uint32_t frame_num = ai_frame.frame_number;
                xSemaphoreGive(ai_mutex);

                float person_score = run_person_detection(data, len);
                process_game_logic(person_score);

                if (frame_num % 10 == 0)
                {
                    ESP_LOGI(TAG, "Person: %.2f | Light: %s", person_score, red_light ? "RED" : "GREEN");
                }

                last_processed_frame = frame_num;
            }
            else
            {
                xSemaphoreGive(ai_mutex);
            }
        }

        vTaskDelay(pdMS_TO_TICKS(150));
    }

    vTaskDelete(NULL);
}

// Stream handler
static esp_err_t stream_handler(httpd_req_t *req)
{
    ESP_LOGI(TAG, "Stream client connected");
    log_memory();

    httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    stream_active = true;
    uint32_t last_streamed_frame = 0;

    while (true)
    {
        uint8_t *frame_data = NULL;
        size_t frame_len = 0;
        uint32_t frame_num = 0;

        if (xSemaphoreTake(stream_mutex, pdMS_TO_TICKS(500)) == pdTRUE)
        {
            if (stream_frame.valid && stream_frame.frame_number != last_streamed_frame)
            {
                frame_data = stream_frame.data;
                frame_len = stream_frame.len;
                frame_num = stream_frame.frame_number;
            }
            xSemaphoreGive(stream_mutex);
        }

        if (frame_data != NULL)
        {
            uint8_t *jpg_buf = NULL;
            size_t jpg_len = 0;

            // Create temporary fb structure for conversion
            camera_fb_t temp_fb = {
                .buf = frame_data,
                .len = frame_len,
                .width = 96,
                .height = 96,
                .format = PIXFORMAT_GRAYSCALE
            };

            bool converted = frame2jpg(&temp_fb, 50, &jpg_buf, &jpg_len);

            if (converted && jpg_buf != NULL)
            {
                esp_err_t res = ESP_OK;
                if (httpd_resp_send_chunk(req, "--frame\r\n", 9) != ESP_OK ||
                    httpd_resp_send_chunk(req, "Content-Type: image/jpeg\r\n\r\n", 28) != ESP_OK ||
                    httpd_resp_send_chunk(req, (const char *)jpg_buf, jpg_len) != ESP_OK ||
                    httpd_resp_send_chunk(req, "\r\n", 2) != ESP_OK)
                {
                    res = ESP_FAIL;
                }

                free(jpg_buf);

                if (res != ESP_OK)
                {
                    break;
                }

                last_streamed_frame = frame_num;
            }
        }

        vTaskDelay(pdMS_TO_TICKS(150));
    }

    stream_active = false;
    ESP_LOGI(TAG, "Stream disconnected");
    log_memory();
    return ESP_OK;
}

static esp_err_t index_handler(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html");
    const char *html = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
    <title>ESP32 Game</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body {
            text-align: center;
            margin: 0;
            padding: 10px;
            background: #000;
            color: #fff;
        }
        .container {
            max-width: 400px;
            margin: 0 auto;
            padding: 15px;
        }
        #stream {
            width: 100%;
            border: 2px solid #0f0;
            border-radius: 5px;
        }
        .status-box {
            background: #333;
            padding: 8px;
            border-radius: 5px;
            margin: 10px 0;
            font-size: 13px;
        }
        button {
            padding: 8px 16px;
            margin: 5px;
            font-size: 13px;
            cursor: pointer;
            background: #0a0;
            color: #fff;
            border: none;
            border-radius: 5px;
        }
        .red { color: #f00; font-weight: bold; }
        .green { color: #0f0; font-weight: bold; }
        .hit { animation: flash 0.5s infinite; }
        @keyframes flash {
            0%, 100% { color: #fff; }
            50% { color: #f00; }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Green Light, Red Light</h1>
        <div class="status-box">
            <p>Game: <span id="game-state">Active</span></p>
            <p>Light: <span id="current-light" class="red">🔴 RED</span></p>
            <p>Status: <span id="hit-status">Ready</span></p>
            <p>Stream: <span id="stream-status">Connecting...</span></p>
        </div>
        <div>
            <button onclick="toggleGame()">Stop Game</button>
            <button onclick="toggleLight()">Toggle Light</button>
            <button onclick="testHit()" style="background: #f00;">Test Hit</button>
        </div>
        <div style="margin: 15px 0">
            <img id="stream" src="/stream">
        </div>
    </div>
    <script>
        let isGameActive = true;
        let isRedLight = true;
        let hitActive = false;

        function toggleGame() {
            isGameActive = !isGameActive;
            document.getElementById('game-state').textContent = isGameActive ? 'Active' : 'Paused';
            document.querySelector('button[onclick="toggleGame()"]').textContent = isGameActive ? 'Stop Game' : 'Start Game';
            fetch('/c?cmd=' + (isGameActive ? 'start' : 'stop')).catch(e => console.error(e));
        }

        function toggleLight() {
            isRedLight = !isRedLight;
            const lightEl = document.getElementById('current-light');
            lightEl.innerHTML = isRedLight ? '🔴 RED' : '🟢 GREEN';
            lightEl.className = isRedLight ? 'red' : 'green';
            fetch('/c?cmd=' + (isRedLight ? 'red' : 'green')).catch(e => console.error(e));
        }

        function testHit() {
            if (hitActive) return;
            hitActive = true;
            const statusEl = document.getElementById('hit-status');
            statusEl.textContent = '💥 PLAYER HIT!';
            statusEl.className = 'hit';
            
            fetch('/c?cmd=testhit').catch(e => console.error(e));
            
            setTimeout(() => {
                statusEl.textContent = 'Ready';
                statusEl.className = '';
                hitActive = false;
            }, 5000);
        }

        const streamImg = document.getElementById('stream');
        const statusText = document.getElementById('stream-status');
        streamImg.onload = () => {
            statusText.textContent = 'Connected';
            statusText.style.color = '#0f0';
        };
        streamImg.onerror = () => {
            statusText.textContent = 'Reconnecting...';
            statusText.style.color = 'orange';
            setTimeout(() => { streamImg.src = '/stream?t=' + Date.now(); }, 2000);
        };
    </script>
</body>
</html>
)rawliteral";
    
    return httpd_resp_send(req, html, strlen(html));
}

static esp_err_t control_handler(httpd_req_t *req)
{
    char buf[100];
    size_t buf_len = httpd_req_get_url_query_len(req) + 1;

    if (buf_len > 1 && httpd_req_get_url_query_str(req, buf, buf_len) == ESP_OK)
    {
        char param[32];
        if (httpd_query_key_value(buf, "cmd", param, sizeof(param)) == ESP_OK)
        {
            if (strcmp(param, "red") == 0)
            {
                red_light = true;
                send_command("OFF");
            }
            else if (strcmp(param, "green") == 0)
            {
                red_light = false;
                send_command("ON");
            }
            else if (strcmp(param, "toggle") == 0)
            {
                toggle_light();
            }
            else if (strcmp(param, "start") == 0)
            {
                game_active = true;
            }
            else if (strcmp(param, "stop") == 0)
            {
                game_active = false;
            }
            else if (strcmp(param, "testhit") == 0)  // Add test command
            {
                send_hit_signal();
            }
        }
    }

    httpd_resp_send(req, "OK", 2);
    return ESP_OK;
}

void start_webserver()
{
    ESP_LOGI(TAG, "Starting web server");

    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;
    config.max_open_sockets = 3;
    config.lru_purge_enable = true;
    config.stack_size = 6144;
    config.recv_wait_timeout = 5;
    config.send_wait_timeout = 5;

    if (httpd_start(&stream_httpd, &config) == ESP_OK)
    {
        httpd_uri_t index_uri = {.uri = "/", .method = HTTP_GET, .handler = index_handler};
        httpd_register_uri_handler(stream_httpd, &index_uri);

        httpd_uri_t stream_uri = {.uri = "/stream", .method = HTTP_GET, .handler = stream_handler};
        httpd_register_uri_handler(stream_httpd, &stream_uri);

        httpd_uri_t control_uri = {.uri = "/c", .method = HTTP_GET, .handler = control_handler};
        httpd_register_uri_handler(stream_httpd, &control_uri);

        ESP_LOGI(TAG, "Web server started");
    }
}

void init_wifi_ap()
{
    ESP_LOGI(TAG, "Initializing WiFi AP");

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ap_netif = esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));

    wifi_config_t wifi_config = {};
    strcpy((char *)wifi_config.ap.ssid, "ESP32-Game");
    wifi_config.ap.ssid_len = strlen("ESP32-Game");
    wifi_config.ap.channel = 1;
    wifi_config.ap.password[0] = '\0';
    wifi_config.ap.max_connection = 2;
    wifi_config.ap.authmode = WIFI_AUTH_OPEN;

    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "WiFi AP: ESP32-Game");
}

void init_esp_now()
{
    ESP_LOGI(TAG, "Initializing ESP-NOW");
    ESP_ERROR_CHECK(esp_now_init());
    esp_now_register_send_cb(espnow_send_cb);

    esp_now_peer_info_t peerInfo = {};
    memcpy(peerInfo.peer_addr, peer_mac, 6);
    peerInfo.channel = 1;
    peerInfo.encrypt = false;
    peerInfo.ifidx = WIFI_IF_AP;

    ESP_ERROR_CHECK(esp_now_add_peer(&peerInfo));
    ESP_LOGI(TAG, "ESP-NOW ready");
}

extern "C" void app_main(void)
{
    ESP_LOGI(TAG, "Starting ESP32-CAM Game");

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND)
    {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ai_mutex = xSemaphoreCreateMutex();
    stream_mutex = xSemaphoreCreateMutex();

    init_wifi_ap();
    vTaskDelay(pdMS_TO_TICKS(500));

    init_esp_now();
    vTaskDelay(pdMS_TO_TICKS(100));

    if (init_camera() != ESP_OK)
    {
        ESP_LOGE(TAG, "Camera init failed!");
        return;
    }

    if (!init_tflite())
    {
        ESP_LOGE(TAG, "TFLite init failed!");
        return;
    }

    ESP_LOGI(TAG, "Stabilizing...");
    vTaskDelay(pdMS_TO_TICKS(1500));

    start_webserver();

    game_active = true;
    red_light = true;
    send_command("OFF");

    ESP_LOGI(TAG, "===========================");
    ESP_LOGI(TAG, "Connect: ESP32-Game");
    ESP_LOGI(TAG, "URL: http://192.168.4.1");
    ESP_LOGI(TAG, "===========================");

    log_memory();

    xTaskCreatePinnedToCore(camera_task, "cam", 4096, NULL, 5, NULL, 1);
    xTaskCreatePinnedToCore(ai_task, "ai", 4096, NULL, 4, NULL, 0);

    // Fast toggle timing - 5 seconds each state
    const int TOGGLE_INTERVAL_MS = 5000; // 5 seconds
    int64_t last_toggle_time = esp_timer_get_time() / 1000;

    while (1)
    {
        int64_t current_time = esp_timer_get_time() / 1000;
        
        if (game_active && (current_time - last_toggle_time) >= TOGGLE_INTERVAL_MS)
        {
            toggle_light();
            last_toggle_time = current_time;
        }

        // Log memory every 30 seconds
        static int64_t last_memory_log = 0;
        if ((current_time - last_memory_log) >= 30000)
        {
            log_memory();
            last_memory_log = current_time;
        }
        
        vTaskDelay(pdMS_TO_TICKS(100));
    }
}