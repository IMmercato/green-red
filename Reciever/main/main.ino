#include <esp_now.h>
#include <WiFi.h>

// For standard ESP32 DevKit, D4 is GPIO 4
#define LED_GRE 4
#define LED_RED 5

bool hit_animation_active = false;
unsigned long hit_animation_end = 0;

void start_hit_animation() {
    hit_animation_active = true;
    hit_animation_end = millis() + 3000 + random(2000); // 3-5 seconds random
    Serial.println("💥 HIT ANIMATION STARTED!");
}

void update_hit_animation() {
    if (!hit_animation_active) return;
    
    if (millis() > hit_animation_end) {
        hit_animation_active = false;
        digitalWrite(LED_GRE, LOW);
        digitalWrite(LED_RED, LOW);
        Serial.println("Hit animation complete");
        return;
    }
    
    // Flash both LEDs alternately
    static bool flash_state = false;
    flash_state = !flash_state;
    
    if (flash_state) {
        digitalWrite(LED_GRE, HIGH);
        digitalWrite(LED_RED, LOW);
    } else {
        digitalWrite(LED_GRE, LOW);
        digitalWrite(LED_RED, HIGH);
    }
}

// Callback for when data is received
void data_receive_cb(const esp_now_recv_info_t *recv_info, const uint8_t *data, int len) {
    char buf[16];
    int copy_len = (len < sizeof(buf) - 1) ? len : sizeof(buf) - 1;
    memcpy(buf, data, copy_len);
    buf[copy_len] = '\0';

    Serial.print("Received message: ");
    Serial.print(buf);
    Serial.print(" from MAC: ");
    for (int i = 0; i < 6; i++) {
        Serial.printf("%02X%s", recv_info->src_addr[i], (i == 5) ? "" : ":");
    }
    Serial.println();

    if (strcmp(buf, "ON") == 0) {
        if (!hit_animation_active) {
            digitalWrite(LED_GRE, HIGH);
            digitalWrite(LED_RED, LOW);
        }
    } else if (strcmp(buf, "OFF") == 0) {
        if (!hit_animation_active) {
            digitalWrite(LED_RED, HIGH);
            digitalWrite(LED_GRE, LOW);
        }
    } else if (strcmp(buf, "HIT") == 0) {
        start_hit_animation();
    }
}

void setup() {
    Serial.begin(115200);
    randomSeed(analogRead(0)); // Seed random for animation duration

    // Setup GPIO
    pinMode(LED_GRE, OUTPUT);
    pinMode(LED_RED, OUTPUT);
    
    // Start with both off
    digitalWrite(LED_GRE, LOW);
    digitalWrite(LED_RED, LOW);

    // Initialize WiFi in Station mode
    WiFi.mode(WIFI_STA);
    WiFi.disconnect(); // We don't want to connect to an AP

    // Initialize ESP-NOW
    if (esp_now_init() != ESP_OK) {
        Serial.println("Error initializing ESP-NOW");
        return;
    }

    // Register receive callback
    esp_now_register_recv_cb(data_receive_cb);

    Serial.println("ESP32 Receiver Started. Listening...");
}

void loop() {
    update_hit_animation();
    delay(200); // Update animation every 200ms
}