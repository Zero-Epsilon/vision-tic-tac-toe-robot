#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();

/* ---------------- SERVO CALIBRATION ---------------- */
#define SERVOMIN_1 212
#define SERVOMAX_1 510
#define SERVOMIN_2 150
#define SERVOMAX_2 500
#define SERVOMIN   150
#define SERVOMAX   550

/* ---------------- GRIPPER ANGLES ---------------- */
#define GRIP_OPEN   30
#define GRIP_CLOSE  50

/* ---------------- ARM DIMENSIONS ---------------- */
#define L1 11.5
#define L2 11.5
#define L3 4.0
#define BASE_HEIGHT 7.5

/* ---------------- CHANNELS ---------------- */
#define BASE_CH     0
#define SHOULDER_A  1
#define SHOULDER_B  2
#define ELBOW_CH    3
#define WRIST_CH    4
#define GRIPPER_CH  5

/* ---------------- OFFSETS ---------------- */
#define ELBOW_OFFSET  20
#define WRIST_OFFSET -12

/* ---------------- HOME ---------------- */
#define HOME_BASE     90
#define HOME_SHOULDER 90
#define HOME_ELBOW    90
#define HOME_WRIST    90

/* ---------------- MAPPERS ---------------- */
int angleToPulse1(int angle) {
  return map(constrain(angle, 0, 180), 0, 180, SERVOMIN_1, SERVOMAX_1);
}

int angleToPulse2(int angle) {
  return map(constrain(angle, 0, 180), 0, 180, SERVOMIN_2, SERVOMAX_2);
}

int angleToPulse(int angle) {
  return map(constrain(angle, 0, 180), 0, 180, SERVOMIN, SERVOMAX);
}

/* ---------------- SETTERS ---------------- */
void setBase(int angle) {
  pwm.setPWM(BASE_CH, 0, angleToPulse(angle));
}

void setShoulder(int angle) {
  angle = constrain(angle, 0, 180);
  pwm.setPWM(SHOULDER_A, 0, angleToPulse1(angle));
  pwm.setPWM(SHOULDER_B, 0, angleToPulse2(180 - angle));
}

void setElbow(int angle) {
  pwm.setPWM(ELBOW_CH, 0, angleToPulse(constrain(angle + ELBOW_OFFSET, 0, 180)));
}

void setWrist(int angle) {
  pwm.setPWM(WRIST_CH, 0, angleToPulse(constrain(angle + WRIST_OFFSET, 0, 180)));
}

void setGripper(bool open) {
  int a = open ? GRIP_OPEN : GRIP_CLOSE;
  pwm.setPWM(GRIPPER_CH, 0, angleToPulse(a));
}

/* ---------------- HOME ---------------- */
void goHome() {
  setBase(HOME_BASE);
  setShoulder(HOME_SHOULDER);
  setElbow(HOME_ELBOW);
  setWrist(HOME_WRIST);
  setGripper(true);
}

/* ---------------- IK SOLVER ---------------- */
bool solveIK(float x, float y, float z,
             int &baseAngle, int &shoulderAngle,
             int &elbowAngle, int &wristAngle) {

  float zAdj = BASE_HEIGHT - z;

  baseAngle = 90 - (int)degrees(atan2(y, x));
  baseAngle = constrain(baseAngle, 0, 180);

  float r = sqrt(x*x + y*y) - L3;
  float D = sqrt(r*r + zAdj*zAdj);

  if (D > (L1 + L2) || D < fabs(L1 - L2)) return false;

  float cosElbow = (L1*L1 + L2*L2 - D*D) / (2.0*L1*L2);
  cosElbow = constrain(cosElbow, -1.0, 1.0);
  elbowAngle = 180 - degrees(acos(cosElbow));

  float alpha = atan2(zAdj, r);
  float cosAlpha = (L1*L1 + D*D - L2*L2) / (2.0*L1*D);
  cosAlpha = constrain(cosAlpha, -1.0, 1.0);
  float beta = acos(cosAlpha);

  shoulderAngle = 90 + degrees(alpha + beta);

  wristAngle = 90 - degrees(alpha + beta) + elbowAngle;

  return true;
}

/* ---------------- MOVE ---------------- */
void moveToPoint(float x, float y, float z, bool gripOpen) {

  int b, s, e, w;

  if (solveIK(x, y, z, b, s, e, w)) {
    setBase(b);
    setShoulder(s);
    setElbow(e);
    setWrist(w);
    setGripper(gripOpen);
  }
}

/* ---------------- SETUP ---------------- */
void setup() {
  Serial.begin(115200);
  Wire.setClock(400000);

  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  delay(500);

  goHome();
}

/* ---------------- LOOP (JETSON CONTROL) ---------------- */
void loop() {

  if (Serial.available()) {

    char cmd = Serial.read();   // P or L

    float x = Serial.parseFloat();
    float y = Serial.parseFloat();
    float z = Serial.parseFloat();

    if (cmd == 'P') {

      moveToPoint(x, y, z, true);   // open while going down
      delay(300);

      setGripper(false);            // close (pick)
      delay(300);

      moveToPoint(x, y, z + 5, false);

    }

    else if (cmd == 'L') {

      moveToPoint(x, y, z + 5, false);
      delay(300);

      moveToPoint(x, y, z, false);

      setGripper(true);             // open (place)
      delay(300);

      goHome();
    }
  }
}