"""Teach the SO101 by hand, then replay the saved poses to pick and place a piece.

Records one home pose, 5 pickup poses and 9 board cells (cell_1 to cell_9).
"""
import time
import json
import os
import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


# =========================
# USER SETTINGS
# =========================

PORT = "/dev/ttyACM0"
ROBOT_ID = "test_follower"

POSE_FILE = "so101_tic_tac_toe_poses.json"

# Number of pickup positions
# Example: 5 boxes/blocks
NUM_PICKUP_POSITIONS = 5

# Tic tac toe has 9 cells
NUM_PLACEMENT_POSITIONS = 9

# Movement settings
MOVE_STEPS = 80
MOVE_DELAY = 0.025

# Gripper values
# You may need to change these depending on your robot.
GRIPPER_OPEN = 40
GRIPPER_CLOSED = 5

# If your gripper key has a different name, change this after checking printed keys.
GRIPPER_KEY_CANDIDATES = [
    "gripper",
    "gripper.pos",
    "gripper_position",
    "joint_5",
    "motor_5",
]


# =========================
# ROBOT CONNECTION
# =========================

def connect_robot():
    config = SOFollowerRobotConfig(
        port=PORT,
        id=ROBOT_ID,
        use_degrees=True,
    )

    robot = SOFollower(config)
    robot.connect()
    print("Robot connected.")
    return robot


# =========================
# TORQUE FUNCTIONS
# =========================

def disable_torque_safely(robot):
    """
    This tries different possible LeRobot torque-disable methods.
    If none work, the script still continues.
    """

    print("\nTrying to disable torque so you can move the arm by hand...")

    possible_calls = [
        lambda: robot.bus.disable_torque(),
        lambda: robot.bus.disable_torque("all"),
        lambda: robot.bus.write("Torque_Enable", 0),
        lambda: robot.bus.write("Torque_Enable", 0, "all"),
    ]

    for call in possible_calls:
        try:
            call()
            print("Torque disabled.")
            return True
        except Exception:
            pass

    print("Could not disable torque automatically.")
    print("If the robot is locked, you may need to disable torque using your LeRobot motor setup tool.")
    return False


def enable_torque_safely(robot):
    """
    This tries different possible LeRobot torque-enable methods.
    """

    print("\nTrying to enable torque for playback...")

    possible_calls = [
        lambda: robot.bus.enable_torque(),
        lambda: robot.bus.enable_torque("all"),
        lambda: robot.bus.write("Torque_Enable", 1),
        lambda: robot.bus.write("Torque_Enable", 1, "all"),
    ]

    for call in possible_calls:
        try:
            call()
            print("Torque enabled.")
            return True
        except Exception:
            pass

    print("Could not enable torque automatically.")
    print("Playback may still work if send_action enables the motors internally.")
    return False


# =========================
# OBSERVATION / ACTION HELPERS
# =========================

def extract_pose_from_observation(obs):
    """
    Converts robot.get_observation() into a clean dictionary of joint angles.

    It handles common LeRobot observation formats:
    1. {"shoulder_pan": 12.3, "elbow": 45.0, ...}
    2. {"observation.state": np.array([...])}
    3. {"joint_0": ..., "joint_1": ...}
    """

    pose = {}

    for key, value in obs.items():
        # Skip image/camera fields
        if "image" in key.lower() or "camera" in key.lower():
            continue

        # Case 1: scalar numeric joint values
        if isinstance(value, (int, float, np.integer, np.floating)):
            pose[key] = float(value)

        # Case 2: numpy array/list state
        elif isinstance(value, (list, tuple, np.ndarray)):
            arr = np.array(value).flatten()

            if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                for i, angle in enumerate(arr):
                    pose[f"joint_{i}"] = float(angle)

    if len(pose) == 0:
        raise RuntimeError(
            "Could not extract joint angles from observation.\n"
            f"Observation keys were: {list(obs.keys())}\n"
            "Run the print observation option and check the format."
        )

    return pose


def get_current_pose(robot):
    obs = robot.get_observation()
    pose = extract_pose_from_observation(obs)
    return pose


def build_action_from_pose(pose):
    """
    For many SO101 / LeRobot setups, send_action accepts a dictionary of joint angles.
    This function returns the same pose dictionary.

    If your robot complains about action format, print robot.get_observation()
    and we can adjust this.
    """

    return pose.copy()


def find_gripper_key(pose):
    for candidate in GRIPPER_KEY_CANDIDATES:
        if candidate in pose:
            return candidate

    # Backup: use any key containing "gripper"
    for key in pose.keys():
        if "gripper" in key.lower():
            return key

    return None


# =========================
# RECORDING FUNCTIONS
# =========================

def record_single_pose(robot, pose_name):
    print("\n----------------------------------------")
    print(f"Move the robot by hand to: {pose_name}")
    input("Press ENTER when the robot is in position...")

    pose = get_current_pose(robot)

    print(f"\nRecorded pose: {pose_name}")
    for key, value in pose.items():
        print(f"  {key}: {value:.3f}")

    return pose


def record_all_poses(robot):
    poses = {}

    print("\n========== RECORDING MODE ==========")
    print("You will move the robot by hand and press ENTER to save each pose.")

    disable_torque_safely(robot)

    poses["home"] = record_single_pose(robot, "HOME POSITION")

    poses["pickup"] = {}
    for i in range(1, NUM_PICKUP_POSITIONS + 1):
        poses["pickup"][f"pickup_{i}"] = record_single_pose(
            robot,
            f"PICKUP POSITION {i}"
        )

    poses["placement"] = {}
    for i in range(1, NUM_PLACEMENT_POSITIONS + 1):
        poses["placement"][f"cell_{i}"] = record_single_pose(
            robot,
            f"TIC TAC TOE CELL {i}"
        )

    with open(POSE_FILE, "w") as f:
        json.dump(poses, f, indent=4)

    print("\nAll poses saved successfully.")
    print(f"Saved file: {POSE_FILE}")


# =========================
# MOVEMENT FUNCTIONS
# =========================

def move_smoothly(robot, start_pose, target_pose,
                  steps=MOVE_STEPS, delay=MOVE_DELAY):
    """
    Interpolates between current pose and target pose.
    """

    common_keys = [
        key for key in target_pose.keys()
        if key in start_pose
    ]

    if len(common_keys) == 0:
        raise RuntimeError(
            "No matching joint keys between start pose and target pose."
        )

    for step in range(1, steps + 1):
        alpha = step / steps
        intermediate_pose = {}

        for key in common_keys:
            intermediate_pose[key] = (
                start_pose[key]
                + alpha * (target_pose[key] - start_pose[key])
            )

        action = build_action_from_pose(intermediate_pose)
        robot.send_action(action)
        time.sleep(delay)


def move_to_pose(robot, target_pose, gripper=None):
    """
    Move to a saved pose. Pass gripper to hold it at a fixed value during the
    move, so the gripper angle saved with the pose cannot open it mid-carry.
    """
    current_pose = get_current_pose(robot)
    if gripper is not None:
        gripper_key = find_gripper_key(target_pose)
        if gripper_key is not None:
            target_pose = {**target_pose, gripper_key: gripper}
    move_smoothly(robot, current_pose, target_pose)


def set_gripper(robot, current_pose, value):
    gripper_key = find_gripper_key(current_pose)

    if gripper_key is None:
        print("No gripper key found. Skipping gripper command.")
        return

    target_pose = current_pose.copy()
    target_pose[gripper_key] = value

    print(f"Moving gripper {gripper_key} to {value}")
    move_to_pose(robot, target_pose)


# =========================
# PLAYBACK FUNCTIONS
# =========================

def load_poses():
    if not os.path.exists(POSE_FILE):
        raise FileNotFoundError(
            f"Could not find {POSE_FILE}. Record poses first."
        )

    with open(POSE_FILE, "r") as f:
        poses = json.load(f)

    return poses


def test_move_to_saved_pose(robot):
    poses = load_poses()

    print("\nAvailable poses:")
    print("home")

    for key in poses["pickup"].keys():
        print(key)

    for key in poses["placement"].keys():
        print(key)

    name = input("\nEnter pose name to move to: ").strip()

    if name == "home":
        target = poses["home"]
    elif name in poses["pickup"]:
        target = poses["pickup"][name]
    elif name in poses["placement"]:
        target = poses["placement"][name]
    else:
        print("Invalid pose name.")
        return

    enable_torque_safely(robot)
    move_to_pose(robot, target)
    print(f"Moved to {name}")


def pick_and_place(robot, pickup_name, cell_name):
    poses = load_poses()

    home = poses["home"]
    pickup_pose = poses["pickup"][pickup_name]
    placement_pose = poses["placement"][cell_name]

    enable_torque_safely(robot)

    print("\nStarting pick and place sequence.")
    print(f"Pickup: {pickup_name}")
    print(f"Place: {cell_name}")

    # Go home
    print("Moving to home...")
    move_to_pose(robot, home)

    # Open gripper
    current_pose = get_current_pose(robot)
    set_gripper(robot, current_pose, GRIPPER_OPEN)
    time.sleep(0.5)

    # Move to pickup
    print("Moving to pickup position...")
    move_to_pose(robot, pickup_pose, gripper=GRIPPER_OPEN)
    time.sleep(0.5)

    # Close gripper
    current_pose = get_current_pose(robot)
    set_gripper(robot, current_pose, GRIPPER_CLOSED)
    time.sleep(0.5)

    # Move back home
    print("Moving back to home...")
    move_to_pose(robot, home, gripper=GRIPPER_CLOSED)
    time.sleep(0.5)

    # Move to placement cell
    print("Moving to placement cell...")
    move_to_pose(robot, placement_pose, gripper=GRIPPER_CLOSED)
    time.sleep(0.5)

    # Open gripper to release block
    current_pose = get_current_pose(robot)
    set_gripper(robot, current_pose, GRIPPER_OPEN)
    time.sleep(0.5)

    # Return home
    print("Returning home...")
    move_to_pose(robot, home, gripper=GRIPPER_OPEN)

    print("Pick and place complete.")


def manual_pick_and_place_menu(robot):
    poses = load_poses()

    print("\nAvailable pickup positions:")
    for key in poses["pickup"].keys():
        print(" ", key)

    pickup_name = input(
        "Enter pickup name, example pickup_1: "
    ).strip()

    print("\nAvailable tic tac toe cells:")
    for key in poses["placement"].keys():
        print(" ", key)

    cell_name = input(
        "Enter cell name, example cell_5: "
    ).strip()

    if pickup_name not in poses["pickup"]:
        print("Invalid pickup name.")
        return

    if cell_name not in poses["placement"]:
        print("Invalid cell name.")
        return

    pick_and_place(robot, pickup_name, cell_name)


# =========================
# MAIN MENU
# =========================

def print_current_observation(robot):
    obs = robot.get_observation()

    print("\nRaw observation:")
    print(obs)

    print("\nExtracted pose:")
    pose = extract_pose_from_observation(obs)
    for key, value in pose.items():
        print(f"{key}: {value:.3f}")


def main():
    robot = connect_robot()

    try:
        while True:
            print("\n========================================")
            print("SO101 TIC TAC TOE POSE RECORDER")
            print("========================================")
            print("1  - Record all poses")
            print("2  - Print current robot angles")
            print("3  - Move to one saved pose")
            print("4  - Pick and place one block")
            print("5  - Disable torque")
            print("6  - Enable torque")
            print("q  - Quit")

            choice = input("\nEnter choice: ").strip().lower()

            if choice == "1":
                record_all_poses(robot)

            elif choice == "2":
                print_current_observation(robot)

            elif choice == "3":
                test_move_to_saved_pose(robot)

            elif choice == "4":
                manual_pick_and_place_menu(robot)

            elif choice == "5":
                disable_torque_safely(robot)

            elif choice == "6":
                enable_torque_safely(robot)

            elif choice == "q":
                break

            else:
                print("Invalid choice.")

    finally:
        robot.disconnect()
        print("Robot disconnected.")


if __name__ == "__main__":
    main()
