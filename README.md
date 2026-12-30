# Vision-Guided Tic-Tac-Toe Robot

A robot arm that plays tic-tac-toe against a person on a real board. A camera reads the board, a Jetson Orin Nano picks the best move, and the arm places the piece.

| The arm placing a piece (2x speed) | What the camera sees (4x speed) |
|---|---|
| ![SO101 arm placing a piece](docs/arm_move.gif) | ![Board tracking and move selection](docs/board_tracking.gif) |

## How it works

```mermaid
flowchart LR
    A[Pi Camera V2] --> B[Find ArUco markers]
    B --> C[Flatten the board view]
    C --> D[Read piece colors in 9 cells]
    D --> E[Minimax picks a move]
    E --> F[Arm places the piece]
```

- **Board tracking:** four ArUco markers let the system follow the board when the camera or paper shifts. A perspective transform turns the angled view into a flat 450 x 450 image.
- **Reading pieces:** each cell is classified as orange, blue or empty with HSV color thresholds.
- **Choosing a move:** Minimax searches every remaining game.
- **Keeping up with the camera:** markers are checked every 3rd frame and pieces every 5th, with a GStreamer pipeline that drops old frames.

## The full game program

[`play_game.py`](play_game.py) runs the whole loop: wait for the person's piece, choose a move, place a piece, then check with the camera that it landed in the right cell. If it did not, the program asks for help and carries on.

**This is a rebuild.** The final code used in our April 2026 demo was on a lab Jetson that has been returned. I rebuilt it in December 2026 from our earlier vision, Minimax and arm scripts, and tested it against the demo video. It has not been run on the real arm yet.

![The rebuilt vision reading our demo game](docs/rebuilt_vision.gif)

Orange boxes are the person's pieces and green boxes are the robot's. When only watching a video, the program can count a piece while the arm is still holding it over the cell. In a real game it checks after the arm has moved away.

The rebuilt vision finds the board from the printed markers alone, so the corners no longer need to be clicked. It still works when the arm hides some of the markers.

## Results

| Part | Result |
|---|---|
| Move selection | 681 games, covering every possible human play: 498 robot wins, 183 draws, **0 losses** |
| Marker detection, flattening and color reading | Worked in our subsystem tests |
| Rebuilt vision on the demo video | All 9 moves read correctly, in the right order |
| Rebuilt game loop | 400 simulated games with misreads and quick players, half of them with a 30% chance of missing each placement: every game finished and the robot never lost |
| Pick and place (original demo) | In the recorded demo game the arm picked up **4 of 4** pieces and placed 3 in the right cell. One landed in the wrong spot and was moved by hand. The game was played to a full board and ended in a draw. |

Reproduce the first row with `python tests/test_game_logic.py`.

## Two arms

**Version 1: custom 4-DOF arm.** Hobby servos, a PCA9685 driver and an Arduino Mega that solves the inverse kinematics geometrically ([code](arduino/arm_ik/arm_ik.ino)).

![Custom 4-DOF arm](docs/custom_arm.gif)

What went wrong, and what we did:

- **The two shoulder servos fought each other.** They were driven with the wrong mirror formula. Commanding the second servo to `180 - angle` fixed it.
- **The arm could not lift itself at 5 V.** A boost converter to 6 V helped, but the arm still sagged over time.
- **It did not return to the same spot.** Averaging ten calibration trials did not help enough, so the limit was the servos and not the code.

**Version 2: SO101 arm.** We moved to a 6-DOF SO101 with stronger servos, which removed the need to synchronize two shoulder motors. This is the arm in the first clip. We controlled it through [LeRobot](https://github.com/huggingface/lerobot) and tried two ways of positioning it:

| Script | What it does |
|---|---|
| [`record_and_replay.py`](arm_so101/record_and_replay.py) | Teach by hand: move the arm to each pickup slot and cell, save the joint angles, then replay them to pick and place |
| [`move_to_cell_ik.py`](arm_so101/move_to_cell_ik.py) | Inverse kinematics: move to a cell or slot given in centimeters, approaching from 6 cm above |
| [`jog_joints.py`](arm_so101/jog_joints.py) | Move one joint at a time from the keyboard for setup and checks |

## Run it

You need a Jetson with a CSI camera and a print of [`docs/board_aruco.png`](docs/board_aruco.png).

```bash
pip install -r requirements.txt
python play_game.py --video game.mp4   # watch a recorded game, no hardware needed
python play_game.py --dry-run          # camera only: you place the robot's pieces
python play_game.py                    # camera and SO101 arm
```

Record the arm poses first (see below), with `cell_1` at the top left when marker 0 is at the top left. The default piece colors are purple for the robot and black for the person. Use `--pieces blue-orange` for the original set.

OpenCV must be built with GStreamer for the camera pipeline to open. The `pip` version usually is not, so on a Jetson use the system OpenCV if the camera fails to open.

**Original vision script.** `python vision/tic_tac_toe_vision.py` shows the tracking and the suggested move on screen. On the first run, click the board corners in this order: top-left, top-right, bottom-right, bottom-left. Press `r` to redo this and `q` to quit. Orange moves first.

**SO101 arm.** Install [LeRobot](https://github.com/huggingface/lerobot) with its Feetech motor support, connect the arm on `/dev/ttyACM0`, then:

```bash
python arm_so101/record_and_replay.py     # option 1 records poses, option 4 picks and places
export SO101_URDF=/path/to/so101_new_calib.urdf
python arm_so101/move_to_cell_ik.py       # also needs LeRobot's placo extra
```

Keep a hand near the power switch the first time you replay poses.

**Custom arm.** Install the Adafruit PWM Servo Driver library and upload `arduino/arm_ik/arm_ik.ino`. It accepts `P x y z` (pick) and `L x y z` (place) over serial at 115200 baud, in centimeters.

## Known limits

- Color thresholds need retuning when the lighting changes.
- The rebuilt program needs a careful first run on the real arm.
- The recorded poses move straight to each cell, with no lift in between, so the arm can knock pieces already on the board. The inverse kinematics script approaches from above but does not work the gripper yet.
- `record_and_replay.py` was changed after the demo so the gripper stays closed while carrying a piece. That fix has been tested in simulation, not on the arm.
- In `move_to_cell_ik.py`, cell 8 stops 6 cm higher than the other cells. This may be a typo and needs checking on the arm.
- Next: better camera-to-arm calibration, smoother motion, and a more reliable grip.

## Team

Built for ROB-GY 6103 Advanced Mechatronics at NYU Tandon, Spring 2026, by Rishabh Malhotra, Sreenidhi Kamalam Mohan Nirmal Kumar and Sai Sriya Tulluri.

**My part (Rishabh):** Jetson setup, the OpenCV vision system, the ArUco board and the arm code. I rebuilt `play_game.py` and `vision/board_reader.py` afterward with help from an AI assistant.
