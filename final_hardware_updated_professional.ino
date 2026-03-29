#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <DHT.h>
#include <ThingSpeak.h>
#include <ctype.h>
#include <math.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"   // export your trained int8 TFLM model here

// ---------------- WiFi ----------------
#define WIFI_SSID     ""
#define WIFI_PASS     ""

// ---------------- THINGSPEAK ----------------
unsigned long THINGSPEAK_CHANNEL_ID = ;
const char* THINGSPEAK_WRITE_KEY = "";

// ---------------- WHATABOT ----------------
const char* WHATABOT_API_KEY = "";
const char* WHATSAPP_PHONE    = "";

// ================= LCD =================
LiquidCrystal_I2C lcd(0x27, 16, 2);

// ================= SENSORS =================
#define DHTPIN 4
#define DHTTYPE DHT22
DHT dht(DHTPIN, DHTTYPE);

#define TRIG1 5
#define ECHO1 18
#define TRIG2 25
#define ECHO2 26

#define LDR_PIN 34
#define TDS_PIN 35

#define RELAY_PIN 23   // active LOW relay assumed

// ================= TANK CALIBRATION =================
// Tune these to your real readings.
const float T1_EMPTY_CM = 6.40f;
const float T1_FULL_CM  = 2.20f;
const float T2_EMPTY_CM = 4.00f;
const float T2_FULL_CM  = 2.50f;

// ================= THRESHOLDS =================
// Tank 1 (Main)
const float T1_LOW_PCT   = 25.0f;
const float T1_FULL_PCT  = 88.0f;

// Tank 2 (Source)
const float T2_EMPTY_PCT = 25.0f;
const float T2_SAFE_PCT  = 30.0f;
const float T2_FULL_PCT  = 85.0f;

// ================= TIMING =================
const unsigned long FAST_SENSOR_INTERVAL_MS = 700;      // ultrasonic + analog
const unsigned long DHT_INTERVAL_MS         = 2500;     // DHT22 safe interval
const unsigned long HISTORY_SAMPLE_MS       = 60000;    // 1 sample/min for ML
const unsigned long THINGSPEAK_INTERVAL_MS  = 60000;
const unsigned long ML_INTERVAL_MS          = 3600000;  // 1 hour
const unsigned long REMAIN_BANNER_MS        = 600000;    // every 10 minutes after recovery
const unsigned long ML_DISPLAY_MS           = 10000;
const unsigned long REMAIN_DISPLAY_MS       = 5000;
const unsigned long PAGE_ROTATE_MS           = 3500;
const unsigned long LCD_REFRESH_MS          = 150;

// ================= HISTORY (1 HOUR) =================
const int HISTORY_SIZE = 60;
float histTemp[HISTORY_SIZE];
float histHum[HISTORY_SIZE];
float histLdr[HISTORY_SIZE];
float histTds[HISTORY_SIZE];
int histCount = 0;
int histIndex = 0;

// ================= LIVE VALUES =================
float tempC = NAN;
float humPct = NAN;
int   ldrLevel = 0;
int   tdsRaw = 0;

float dist1 = -1.0f;
float dist2 = -1.0f;
float tank1Pct = 0.0f;
float tank2Pct = 0.0f;

float tank1Smooth = 0.0f;
float tank2Smooth = 0.0f;
float tempSmooth = 0.0f;
float humSmooth = 0.0f;
float ldrSmooth = 0.0f;
float tdsSmooth = 0.0f;

bool tank1SmoothInit = false;
bool tank2SmoothInit = false;
bool tempSmoothInit = false;
bool humSmoothInit = false;
bool ldrSmoothInit = false;
bool tdsSmoothInit = false;

bool relayOn = false;
bool pumpCycleActive = false;

// ================= STATES =================
enum AlertState {
  ALERT_NONE,
  ALERT_BOTH_EMPTY,
  ALERT_OVERFLOW
};

AlertState alertState = ALERT_NONE;
bool alertLatched = false;
bool recoveryMode = false;

String growthState = "UNKNOWN";
float growthConfidence = 0.0f;

// ================= ML RUNTIME =================
constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

tflite::MicroErrorReporter micro_error_reporter;
tflite::ErrorReporter* error_reporter = &micro_error_reporter;
const tflite::Model* tflModel = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* inputTensor = nullptr;
TfLiteTensor* outputTensor = nullptr;

// ================= NETWORKING =================
WiFiClient tsClient;
WiFiClientSecure waClient;

// ================= SCHEDULES =================
unsigned long lastFastSensorMs = 0;
unsigned long lastDhtMs = 0;
unsigned long lastHistoryMs = 0;
unsigned long lastThingSpeakMs = 0;
unsigned long lastMlMs = 0;
unsigned long lastRemainBannerMs = 0;
unsigned long mlDisplayUntilMs = 0;
unsigned long remainDisplayUntilMs = 0;
unsigned long lastPageSwitchMs = 0;
unsigned long lastLcdRefreshMs = 0;
unsigned long lastSpinnerMs = 0;
unsigned long lastAlertBeepMs = 0;

// ================= UI =================
enum UiMode {
  UI_NORMAL,
  UI_ALERT,
  UI_ML,
  UI_REMAIN
};

UiMode uiMode = UI_NORMAL;
uint8_t normalPage = 0;
char spinnerFrames[4] = {'|', '/', '-', '\\'};
uint8_t spinnerIndex = 0;

String lastNormalL1 = "";
String lastNormalL2 = "";
String lastAlertL1 = "";
String lastAlertL2 = "";
String lastMlL1 = "";
String lastMlL2 = "";
String lastRemainL1 = "";
String lastRemainL2 = "";

// ================= HELPERS =================
static inline float clampf(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

static inline float updateEma(float current, float &state, bool &inited, float alpha) {
  if (!inited) {
    state = current;
    inited = true;
    return state;
  }
  state = state * (1.0f - alpha) + current * alpha;
  return state;
}

String urlEncode(const String& s) {
  String out;
  out.reserve(s.length() * 3);
  const char hex[] = "0123456789ABCDEF";

  for (size_t i = 0; i < s.length(); i++) {
    unsigned char c = (unsigned char)s[i];
    if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out += (char)c;
    } else if (c == ' ') {
      out += "%20";
    } else {
      out += '%';
      out += hex[(c >> 4) & 0x0F];
      out += hex[c & 0x0F];
    }
  }
  return out;
}

String pad16(const String& s) {
  String out = s;
  if (out.length() > 16) out = out.substring(0, 16);
  while (out.length() < 16) out += ' ';
  return out;
}

void writeLine(uint8_t row, const String& text) {
  lcd.setCursor(0, row);
  lcd.print(pad16(text));
}

void clearLines() {
  writeLine(0, "");
  writeLine(1, "");
}

void setUiMode(UiMode m) {
  if (uiMode != m) {
    uiMode = m;
    lastNormalL1 = "";
    lastNormalL2 = "";
    lastAlertL1 = "";
    lastAlertL2 = "";
    lastMlL1 = "";
    lastMlL2 = "";
    lastRemainL1 = "";
    lastRemainL2 = "";
    clearLines();
  }
}

void lcdCenterPrint(uint8_t row, const String& text) {
  String out = text;
  if (out.length() > 16) out = out.substring(0, 16);

  int pad = (16 - out.length()) / 2;
  lcd.setCursor(0, row);
  for (int i = 0; i < pad; i++) lcd.print(' ');
  lcd.print(out);
  for (int i = pad + out.length(); i < 16; i++) lcd.print(' ');
}

void progressScreen(const String& top, const String& bottom, int percent) {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(top.substring(0, 16));
  lcd.setCursor(0, 1);

  int bars = map(constrain(percent, 0, 100), 0, 100, 0, 16);
  for (int i = 0; i < 16; i++) {
    lcd.print(i < bars ? char(255) : char(' '));
  }

  delay(120);
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(bottom.substring(0, 16));
}

void ensureWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 12000) {
    lcd.setCursor(0, 0);
    lcd.print("Connecting WiFi ");
    lcd.setCursor(0, 1);
    lcd.print("Please wait...  ");
    delay(350);
  }
}

float readUltrasonicOnce(int trig, int echo) {
  digitalWrite(trig, LOW);
  delayMicroseconds(2);
  digitalWrite(trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(trig, LOW);

  unsigned long duration = pulseIn(echo, HIGH, 30000);
  if (duration == 0) return -1.0f;

  return (duration * 0.0343f) / 2.0f;
}

float readUltrasonicStable(int trig, int echo) {
  float sum = 0.0f;
  int valid = 0;

  for (int i = 0; i < 3; i++) {
    float d = readUltrasonicOnce(trig, echo);
    if (d > 0.0f && d < 400.0f) {
      sum += d;
      valid++;
    }
    delay(10);
  }

  if (valid == 0) return -1.0f;
  return sum / valid;
}

float distanceToPercent(float dist, float emptyCm, float fullCm) {
  if (dist < 0.0f) return 0.0f;
  float pct = (emptyCm - dist) / (emptyCm - fullCm) * 100.0f;
  return clampf(pct, 0.0f, 100.0f);
}

void pushHistory(float t, float h, float l, float td) {
  histTemp[histIndex] = t;
  histHum[histIndex]  = h;
  histLdr[histIndex]  = l;
  histTds[histIndex]  = td;

  histIndex = (histIndex + 1) % HISTORY_SIZE;
  if (histCount < HISTORY_SIZE) histCount++;
}

float meanOf(const float* arr, int n) {
  if (n <= 0) return 0.0f;
  float s = 0.0f;
  for (int i = 0; i < n; i++) s += arr[i];
  return s / n;
}

float slopeOf(const float* arr, int n) {
  if (n < 2) return 0.0f;
  return (arr[n - 1] - arr[0]) / float(n - 1);
}

String growthShort() {
  if (growthState == "GOOD") return "GD";
  if (growthState == "AVERAGE") return "AV";
  return "PR";
}

float smoothTempValue() {
  return tempSmoothInit ? tempSmooth : (isnan(tempC) ? 0.0f : tempC);
}

float smoothHumValue() {
  return humSmoothInit ? humSmooth : (isnan(humPct) ? 0.0f : humPct);
}

float smoothLdrValue() {
  return ldrSmoothInit ? ldrSmooth : (float)ldrLevel;
}

float smoothTdsValue() {
  return tdsSmoothInit ? tdsSmooth : (float)tdsRaw;
}

float smoothTank1Value() {
  return tank1SmoothInit ? tank1Smooth : tank1Pct;
}

float smoothTank2Value() {
  return tank2SmoothInit ? tank2Smooth : tank2Pct;
}

void beep(unsigned int ms) {
  // If you add a buzzer later, this is the place.
  // Kept as a stub so the rest of the code stays synchronized.
  (void)ms;
}

// ================= RELAY + STATE MACHINE =================
// Rules:
// 1) Tank1 low/empty + Tank2 safe -> relay ON
// 2) Tank2 full-1 and Tank1 not full -> relay ON
// 3) Keep pump ON until Tank2 reaches empty-1
// 4) Stop when Tank2 empty-1 or Tank1 full
// 5) Alert when both empty
// 6) Alert when both full (overflow risk)
void controlSystemLogic() {
  if (!tank1SmoothInit || !tank2SmoothInit) {
    alertState = ALERT_NONE;
    pumpCycleActive = false;
    relayOn = false;
    digitalWrite(RELAY_PIN, HIGH);
    return;
  }

  bool t1Low   = smoothTank1Value() <= T1_LOW_PCT;
  bool t1Full  = smoothTank1Value() >= T1_FULL_PCT;

  bool t2Empty = smoothTank2Value() <= T2_EMPTY_PCT;
  bool t2Full  = smoothTank2Value() >= T2_FULL_PCT;
  bool t2Safe  = smoothTank2Value() >= T2_SAFE_PCT;

  // Alerts have highest priority
  if (t1Low && t2Empty) {
    alertState = ALERT_BOTH_EMPTY;
    pumpCycleActive = false;
    relayOn = false;
    digitalWrite(RELAY_PIN, HIGH);
    return;
  }

  if (t1Full && t2Full) {
    alertState = ALERT_OVERFLOW;
    pumpCycleActive = false;
    relayOn = false;
    digitalWrite(RELAY_PIN, HIGH);
    return;
  }

  alertState = ALERT_NONE;

  // Start cycle only when not already active
  if (!pumpCycleActive) {
    // Tank1 needs water and Tank2 has enough water
    if ((t1Low && !t2Empty) || (t2Full && !t1Full)) {
      pumpCycleActive = true;
    }
  }

  // Keep pumping until source tank reaches empty-1 OR destination tank becomes full
  if (pumpCycleActive) {
    relayOn = true;

    if (t2Empty || t1Full) {
      pumpCycleActive = false;
      relayOn = false;
    }
  } else {
    relayOn = false;
  }

  digitalWrite(RELAY_PIN, relayOn ? LOW : HIGH);
}

// ================= WHATSAPP =================
void sendWhatsApp(const String& text) {
  ensureWiFi();
  if (WiFi.status() != WL_CONNECTED) return;

  waClient.setInsecure();
  HTTPClient http;

  http.begin(waClient, "https://api.whatabot.io/Whatsapp/RequestSendMessage");
  http.addHeader("Content-Type", "application/x-www-form-urlencoded");

  String body = "ApiKey=" + String(WHATABOT_API_KEY) +
                "&Text=" + urlEncode(text) +
                "&Phone=" + String(WHATSAPP_PHONE);

  http.POST(body);
  http.end();
}

// ================= TINYML =================
String growthLabelFromClass(int cls) {
  if (cls == 2) return "GOOD";
  if (cls == 1) return "AVERAGE";
  return "POOR";
}

int growthCodeFromLabel(const String& label) {
  if (label == "GOOD") return 2;
  if (label == "AVERAGE") return 1;
  return 0;
}

bool fillModelInput() {
  if (!inputTensor) return false;

  int inputCount = inputTensor->dims->data[inputTensor->dims->size - 1];

  float feat4[4] = {
    clampf(smoothTempValue() / 50.0f, 0.0f, 1.0f),
    clampf(smoothHumValue() / 100.0f, 0.0f, 1.0f),
    clampf(smoothLdrValue() / 20.0f, 0.0f, 1.0f),
    clampf(smoothTdsValue() / 1809.0f, 0.0f, 1.0f)
  };

  float avgT  = meanOf(histTemp, histCount);
  float avgH  = meanOf(histHum, histCount);
  float avgL  = meanOf(histLdr, histCount);
  float avgTd = meanOf(histTds, histCount);

  float sT  = slopeOf(histTemp, histCount);
  float sH  = slopeOf(histHum, histCount);
  float sL  = slopeOf(histLdr, histCount);
  float sTd = slopeOf(histTds, histCount);

  float feat8[8] = {
    clampf(avgT / 50.0f, 0.0f, 1.0f),
    clampf(avgH / 100.0f, 0.0f, 1.0f),
    clampf(avgL / 20.0f, 0.0f, 1.0f),
    clampf(avgTd / 1809.0f, 0.0f, 1.0f),
    clampf(sT / 10.0f, -1.0f, 1.0f),
    clampf(sH / 20.0f, -1.0f, 1.0f),
    clampf(sL / 5.0f, -1.0f, 1.0f),
    clampf(sTd / 300.0f, -1.0f, 1.0f)
  };

  if (inputTensor->type == kTfLiteFloat32) {
    if (inputCount == 4) {
      for (int i = 0; i < 4; i++) inputTensor->data.f[i] = feat4[i];
      return true;
    }
    if (inputCount >= 8) {
      for (int i = 0; i < 8; i++) inputTensor->data.f[i] = feat8[i];
      return true;
    }
  } else if (inputTensor->type == kTfLiteInt8) {
    float scale = inputTensor->params.scale;
    int zp = inputTensor->params.zero_point;

    if (inputCount == 4) {
      for (int i = 0; i < 4; i++) {
        int q = (int)roundf(feat4[i] / scale) + zp;
        q = constrain(q, -128, 127);
        inputTensor->data.int8[i] = (int8_t)q;
      }
      return true;
    }

    if (inputCount >= 8) {
      for (int i = 0; i < 8; i++) {
        int q = (int)roundf(feat8[i] / scale) + zp;
        q = constrain(q, -128, 127);
        inputTensor->data.int8[i] = (int8_t)q;
      }
      return true;
    }
  }

  return false;
}

bool runTinyMLPrediction() {
  if (!interpreter || !inputTensor || !outputTensor) return false;
  if (histCount < 10) return false;

  if (!fillModelInput()) return false;
  if (interpreter->Invoke() != kTfLiteOk) return false;

  int cls = 0;
  float best = -9999.0f;

  if (outputTensor->type == kTfLiteFloat32) {
    int outN = outputTensor->dims->data[outputTensor->dims->size - 1];
    for (int i = 0; i < outN; i++) {
      float v = outputTensor->data.f[i];
      if (v > best) {
        best = v;
        cls = i;
      }
    }
    growthConfidence = best;
  } else if (outputTensor->type == kTfLiteInt8) {
    int outN = outputTensor->dims->data[outputTensor->dims->size - 1];
    for (int i = 0; i < outN; i++) {
      float v = (outputTensor->data.int8[i] - outputTensor->params.zero_point) * outputTensor->params.scale;
      if (v > best) {
        best = v;
        cls = i;
      }
    }
    growthConfidence = best;
  } else {
    return false;
  }

  growthState = growthLabelFromClass(cls);
  return true;
}

// ================= THINGSPEAK =================
void sendThingSpeak() {
  ensureWiFi();
  if (WiFi.status() != WL_CONNECTED) return;

  ThingSpeak.setField(1, smoothTempValue());
  ThingSpeak.setField(2, smoothHumValue());
  ThingSpeak.setField(3, smoothLdrValue());
  ThingSpeak.setField(4, smoothTdsValue());
  ThingSpeak.setField(5, smoothTank1Value());
  ThingSpeak.setField(6, smoothTank2Value());
  ThingSpeak.setField(7, growthCodeFromLabel(growthState));
  ThingSpeak.setField(8, relayOn ? 1 : 0);
  ThingSpeak.setStatus(alertState == ALERT_NONE ? String("OK") : String("ALERT"));

  ThingSpeak.writeFields(THINGSPEAK_CHANNEL_ID, THINGSPEAK_WRITE_KEY);
}

// ================= SENSOR READS =================
void readFastSensors() {
  // Ultrasonic
  float newDist1 = readUltrasonicStable(TRIG1, ECHO1);
  delay(20);
  float newDist2 = readUltrasonicStable(TRIG2, ECHO2);

  if (newDist1 > 0.0f) {
    dist1 = newDist1;
    tank1Pct = distanceToPercent(dist1, T1_EMPTY_CM, T1_FULL_CM);
    updateEma(tank1Pct, tank1Smooth, tank1SmoothInit, 0.25f);
  }

  if (newDist2 > 0.0f) {
    dist2 = newDist2;
    tank2Pct = distanceToPercent(dist2, T2_EMPTY_CM, T2_FULL_CM);
    updateEma(tank2Pct, tank2Smooth, tank2SmoothInit, 0.25f);
  }

  // Analog
  int ldrRaw = analogRead(LDR_PIN);
  int tdsRawNow = analogRead(TDS_PIN);

  ldrLevel = map(ldrRaw, 0, 4095, 0, 20);
  tdsRaw = tdsRawNow;

  updateEma((float)ldrLevel, ldrSmooth, ldrSmoothInit, 0.30f);
  updateEma((float)tdsRaw, tdsSmooth, tdsSmoothInit, 0.30f);
}

void readDhtSensor() {
  float t = dht.readTemperature();
  float h = dht.readHumidity();

  if (!isnan(t)) {
    tempC = t;
    updateEma(tempC, tempSmooth, tempSmoothInit, 0.30f);
  }

  if (!isnan(h)) {
    humPct = h;
    updateEma(humPct, humSmooth, humSmoothInit, 0.30f);
  }
}

void sampleHistoryIfNeeded() {
  if (millis() - lastHistoryMs < HISTORY_SAMPLE_MS) return;
  lastHistoryMs = millis();

  if (!isnan(tempC) && !isnan(humPct)) {
    pushHistory(smoothTempValue(), smoothHumValue(), smoothLdrValue(), smoothTdsValue());
  }
}

// ================= ALERTS =================
void sendAlertIfNeeded() {
  if (alertState == ALERT_BOTH_EMPTY) {
    if (!alertLatched) {
      sendWhatsApp("ALERT: Both tanks empty. Pump OFF.");
      alertLatched = true;
      recoveryMode = false;
    }
  } else if (alertState == ALERT_OVERFLOW) {
    if (!alertLatched) {
      sendWhatsApp("ALERT: Overflow risk. Remove excess water.");
      alertLatched = true;
      recoveryMode = false;
    }
  } else {
    if (alertLatched) {
      recoveryMode = true;
      lastRemainBannerMs = millis();
    }
    alertLatched = false;
  }
}

// ================= ML SCHEDULER =================
void handleMLCycle() {
  if ((long)(millis() - lastMlMs) < (long)ML_INTERVAL_MS) return;

  // Keep the timer continuous without resetting it.
  do {
    lastMlMs += ML_INTERVAL_MS;
  } while ((long)(millis() - lastMlMs) >= (long)ML_INTERVAL_MS);

  bool ok = runTinyMLPrediction();
  if (!ok) return;

  String mlMsg = "Growth: " + growthState;

  if (alertState != ALERT_NONE) {
    sendWhatsApp("ALERT + " + mlMsg);
    mlDisplayUntilMs = 0;
  } else {
    sendWhatsApp(mlMsg);
    mlDisplayUntilMs = millis() + ML_DISPLAY_MS;
  }
}

void handleRemainingTimeBanner() {
  if (!recoveryMode || alertState != ALERT_NONE) return;
  if (millis() - lastRemainBannerMs < REMAIN_BANNER_MS) return;

  lastRemainBannerMs = millis();

  unsigned long elapsed = millis() - lastMlMs;
  if (elapsed >= ML_INTERVAL_MS) elapsed = ML_INTERVAL_MS - 1;

  unsigned long remainSec = (ML_INTERVAL_MS - elapsed) / 1000;
  unsigned int remainMin = remainSec / 60;

  String l1 = "Next ML: " + String(remainMin) + "m";
  String l2 = "Please Wait...";

  setUiMode(UI_REMAIN);

  if (l1 != lastRemainL1) {
    writeLine(0, l1);
    lastRemainL1 = l1;
  }
  if (l2 != lastRemainL2) {
    writeLine(1, l2);
    lastRemainL2 = l2;
  }

  remainDisplayUntilMs = millis() + REMAIN_DISPLAY_MS;
}

// ================= LCD DRAW HELPERS =================
void drawBar(int col, int row, int percent) {
  int totalBlocks = map(constrain(percent, 0, 100), 0, 100, 0, 16);

  lcd.setCursor(col, row);

  for (int i = 0; i < 8; i++) {
    int level = totalBlocks - (i * 2);

    if (level >= 2) lcd.write((uint8_t)5);
    else if (level == 1) lcd.write((uint8_t)3);
    else lcd.write((uint8_t)0);
  }
}

void renderAlertLCD() {
  setUiMode(UI_ALERT);

  static bool blink = false;
  static unsigned long lastBlink = 0;

  if (millis() - lastBlink > 500) {
    blink = !blink;
    lastBlink = millis();
  }

  String l1, l2;

  if (alertState == ALERT_BOTH_EMPTY) {
    l1 = blink ? "!!! BOTH EMPTY!" : "                ";
    l2 = "REFILL TANKS NOW";
  } else {
    l1 = blink ? "!!! OVERFLOW !!!" : "                ";
    l2 = "REMOVE WATER NOW";
  }

  if (l1 != lastAlertL1) {
    writeLine(0, l1);
    lastAlertL1 = l1;
  }
  if (l2 != lastAlertL2) {
    writeLine(1, l2);
    lastAlertL2 = l2;
  }
}

void renderMLLCD() {
  setUiMode(UI_ML);

  String l1 = "Growth: " + growthState;
  String l2 = "Conf:" + String(growthConfidence, 2);

  if (l1 != lastMlL1) {
    writeLine(0, l1);
    lastMlL1 = l1;
  }
  if (l2 != lastMlL2) {
    writeLine(1, l2);
    lastMlL2 = l2;
  }
}

void renderNormalLCD() {
  setUiMode(UI_NORMAL);

  if (millis() - lastPageSwitchMs > PAGE_ROTATE_MS) {
    normalPage = (normalPage + 1) % 3;
    lastPageSwitchMs = millis();
    lastNormalL1 = "";
    lastNormalL2 = "";
    clearLines();
  }

  if (millis() - lastSpinnerMs > 250) {
    spinnerIndex = (spinnerIndex + 1) % 4;
    lastSpinnerMs = millis();
  }

  String l1, l2;

  if (normalPage == 0) {
    int t = (int)smoothTempValue();
    int h = (int)smoothHumValue();
    int l = (int)smoothLdrValue();
    char sp = spinnerFrames[spinnerIndex];

    l1 = "T" + String(t) +
         " H" + String(h) +
         " L" + String(l) +
         " " + String(sp);

    l2 = "D" + String((int)smoothTdsValue()) +
         " G:" + growthShort();
  }
  else if (normalPage == 1) {
    l1 = "T1:" + String((int)smoothTank1Value()) + "%";
    l2 = "T2:" + String((int)smoothTank2Value()) + "%";
  }
  else {
    String wifiState = (WiFi.status() == WL_CONNECTED) ? "OK" : "NO";
    int remain = (3600000UL - (millis() - lastMlMs)) / 60000UL;
    if ((long)remain < 0) remain = 0;

    l1 = "P:" + String(relayOn ? "ON" : "OFF") + " W:" + wifiState;
    l2 = "ML:" + growthShort() + " N:" + String(remain) + "m";
  }

  if (l1 != lastNormalL1) {
    writeLine(0, l1);
    lastNormalL1 = l1;
  }

  if (l2 != lastNormalL2) {
    writeLine(1, l2);
    lastNormalL2 = l2;
  }

  if (normalPage == 1) {
    drawBar(8, 0, (int)smoothTank1Value());
    drawBar(8, 1, (int)smoothTank2Value());
  }
}

// ================= BOOT =================
void initTFLM() {
  tflModel = tflite::GetModel(model_tflite);
  if (tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("TFLM schema mismatch");
    while (1) delay(1000);
  }

  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddRelu();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddReshape();

  static tflite::MicroInterpreter staticInterpreter(
    tflModel,
    resolver,
    tensor_arena,
    kTensorArenaSize,
    nullptr,
    nullptr,
    false
  );

  interpreter = &staticInterpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed");
    while (1) delay(1000);
  }

  inputTensor = interpreter->input(0);
  outputTensor = interpreter->output(0);

  Serial.print("Input type: ");
  Serial.println(inputTensor->type);
  Serial.print("Input dims: ");
  for (int i = 0; i < inputTensor->dims->size; i++) {
    Serial.print(inputTensor->dims->data[i]);
    Serial.print(" ");
  }
  Serial.println();
}

void bootSequence() {
  lcd.clear();
  lcdCenterPrint(0, "IOT HYDROP");
  lcdCenterPrint(1, "Booting...");
  delay(800);

  progressScreen("LCD INIT", "Initializing", 10);
  delay(250);

  dht.begin();
  progressScreen("SENSORS", "DHT READY", 25);
  delay(250);

  ensureWiFi();
  if (WiFi.status() == WL_CONNECTED) {
    progressScreen("WIFI", "CONNECTED", 55);
  } else {
    progressScreen("WIFI", "OFFLINE MODE", 55);
  }
  delay(250);

  ThingSpeak.begin(tsClient);
  progressScreen("CLOUD", "THINGSPEAK OK", 70);
  delay(250);

  initTFLM();
  progressScreen("AI CORE", "MODEL LOADED", 90);
  delay(250);

  lcd.clear();
  lcdCenterPrint(0, "SYSTEM READY");
  lcdCenterPrint(1, "Hydroponic AI");
  delay(1200);
}

// ================= SETUP =================
void setup() {
  Serial.begin(115200);

  pinMode(TRIG1, OUTPUT);
  pinMode(ECHO1, INPUT);
  pinMode(TRIG2, OUTPUT);
  pinMode(ECHO2, INPUT);
  digitalWrite(TRIG1, LOW);
  digitalWrite(TRIG2, LOW);

  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, HIGH);

  pinMode(LDR_PIN, INPUT);
  pinMode(TDS_PIN, INPUT);

  Wire.begin(21, 22);
  lcd.begin();
  lcd.backlight();

  // custom bar chars
  byte bar0[8] = {0,0,0,0,0,0,0,0};
  byte bar1[8] = {16,16,16,16,16,16,16,16};
  byte bar2[8] = {24,24,24,24,24,24,24,24};
  byte bar3[8] = {28,28,28,28,28,28,28,28};
  byte bar4[8] = {30,30,30,30,30,30,30,30};
  byte bar5[8] = {31,31,31,31,31,31,31,31};

  lcd.createChar(0, bar0);
  lcd.createChar(1, bar1);
  lcd.createChar(2, bar2);
  lcd.createChar(3, bar3);
  lcd.createChar(4, bar4);
  lcd.createChar(5, bar5);

  bootSequence();

  // Prime the system once after boot so the display is not zeroed.
  readDhtSensor();
  readFastSensors();
  controlSystemLogic();
  sendAlertIfNeeded();
  sampleHistoryIfNeeded();

  lastMlMs = millis();
  lastPageSwitchMs = millis();
  lastRemainBannerMs = millis();
  lastHistoryMs = millis();
}

// ================= LOOP =================
void loop() {
  unsigned long now = millis();

  if (now - lastFastSensorMs >= FAST_SENSOR_INTERVAL_MS) {
    lastFastSensorMs = now;
    readFastSensors();
    controlSystemLogic();
    sendAlertIfNeeded();
  }

  if (now - lastDhtMs >= DHT_INTERVAL_MS) {
    lastDhtMs = now;
    readDhtSensor();
  }

  sampleHistoryIfNeeded();

  if (now - lastThingSpeakMs >= THINGSPEAK_INTERVAL_MS) {
    lastThingSpeakMs = now;
    sendThingSpeak();
  }

  handleMLCycle();
  handleRemainingTimeBanner();

  if (now - lastLcdRefreshMs >= LCD_REFRESH_MS) {
    lastLcdRefreshMs = now;

    if (alertState != ALERT_NONE) {
      renderAlertLCD();
    } else if (now < mlDisplayUntilMs) {
      renderMLLCD();
    } else if (now < remainDisplayUntilMs) {
      // keep remaining banner visible
    } else {
      renderNormalLCD();
    }
  }

  delay(5);
}