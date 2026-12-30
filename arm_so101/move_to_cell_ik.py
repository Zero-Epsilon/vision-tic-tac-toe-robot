"""Move the SO101 gripper to board cells and pickup slots with inverse kinematics.

Targets are in centimeters relative to a home position. Each move goes to a
point above the target first, then down, and asks before moving.
"""
import os
import time
import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.model.kinematics import RobotKinematics


# ---------------- ROBOT SETTINGS ----------------

PORT = "/dev/ttyACM0"
ROBOT_ID = "test_follower"

# Path to the SO101 URDF. Override with: export SO101_URDF=/path/to/file.urdf
URDF_PATH = os.environ.get("SO101_URDF", "so101_new_calib.urdf")
TARGET_FRAME = "gripper_frame_link"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

CM_TO_M = 0.01

ABOVE_HEIGHT_CM = 6.0

STEPS = 120
DELAY = 0.03

MAX_JOINT_CHANGE_DEG = 100.0


# ---------------- POSITIONS RELATIVE TO HOME ----------------
# Home position is treated as (0, 0, 0)
# Format: [x, y, z] in cm
# x = forward from home
# y = left/right from home
# z = up/down from home

CELL_POSITIONS_CM = {
    0: [31, 5, -3],
    1: [26, 5, -3],
    2: [21, 5, -3],

    3: [31, 0, -3],
    4: [26, 0, -3],
    5: [21, 0, -3],

    6: [31, -5, -3],
    7: [26, -5, -3],
    # Cell 8 stops 6 cm higher than the others. This may be a typo for -3:
    # check it on the arm before changing it.
    8: [21, -5, 3],
}

PICK_POSITIONS_CM = {
    1: [19, -12, -3],
    2: [21, -12, -3],
    3: [24, -12, -3],
    4: [27, -12, -3],
    5: [30, -12, -3],
}


# ---------------- HELPER FUNCTIONS ----------------

def cm_to_m(pos_cm):
    return np.array(pos_cm, dtype=float) * CM_TO_M


def get_joint_positions(robot):
    obs = robot.get_observation()
    return np.array(
        [obs[f"{joint}.pos"] for joint in JOINTS],
        dtype=float
    )


def send_joint_positions(robot, q):
    action = {}
    for i, joint in enumerate(JOINTS):
        action[f"{joint}.pos"] = float(q[i])
    robot.send_action(action)


def print_joint_pose(title, q):
    print()
    print(title)
    for joint, value in zip(JOINTS, q):
        print(f"{joint:15s}: {value:8.2f}")
    print()


def smooth_move(robot, q_start, q_goal):
    for i in range(STEPS + 1):
        alpha = i / STEPS
        q = (1.0 - alpha) * q_start + alpha * q_goal
        send_joint_positions(robot, q)
        time.sleep(DELAY)


def get_current_ee_pose(robot, ik_solver):
    q = get_joint_positions(robot)
    pose = ik_solver.forward_kinematics(q)
    return pose


def relative_cm_to_world_m(home_xyz_m, relative_pos_cm):
    """
    Converts your local coordinates into robot/world coordinates.

    home_xyz_m is the robot's actual end-effector position at home.
    relative_pos_cm is the target relative to home, in cm.
    """
    return home_xyz_m + cm_to_m(relative_pos_cm)


def solve_ik(robot, ik_solver, target_xyz_m):
    q_current = get_joint_positions(robot)

    current_pose = ik_solver.forward_kinematics(q_current)

    desired_pose = current_pose.copy()
    desired_pose[0, 3] = target_xyz_m[0]
    desired_pose[1, 3] = target_xyz_m[1]
    desired_pose[2, 3] = target_xyz_m[2]

    q_target = ik_solver.inverse_kinematics(
        current_joint_pos=q_current,
        desired_ee_pose=desired_pose,
        position_weight=1.0,
        orientation_weight=0.0,
    )

    return q_current, q_target, current_pose, desired_pose


def move_to_xyz(robot, ik_solver, target_xyz_m, name="target"):
    print()
    print(f"Solving IK for {name}")
    print(f"Target XYZ meters: {target_xyz_m}")

    q_current, q_target, current_pose, desired_pose = solve_ik(
        robot,
        ik_solver,
        target_xyz_m,
    )

    print()
    print("Current end-effector XYZ meters:")
    print(current_pose[:3, 3])

    print()
    print("Desired end-effector XYZ meters:")
    print(desired_pose[:3, 3])

    print_joint_pose("Current joint angles:", q_current)
    print_joint_pose("IK target joint angles:", q_target)

    joint_change = np.abs(q_target - q_current)

    print("Joint change:")
    for joint, change in zip(JOINTS, joint_change):
        print(f"{joint:15s}: {change:8.2f}")

    if np.any(joint_change > MAX_JOINT_CHANGE_DEG):
        print()
        print("WARNING: One or more joints need a very large movement.")
        print("The robot will NOT move automatically.")
        print("Target may be too far, unsafe, or outside workspace.")
        return False

    confirm = input(
        "\nPress ENTER to move, or type n then ENTER to cancel: "
    )

    if confirm.lower().strip() == "n":
        print("Move cancelled.")
        return False

    smooth_move(robot, q_current, q_target)
    print(f"Moved to {name}.")
    return True


def move_to_relative_position(
    robot,
    ik_solver,
    home_xyz_m,
    relative_position_cm,
    name
):
    target_cm = np.array(relative_position_cm, dtype=float)

    above_cm = target_cm.copy()
    above_cm[2] += ABOVE_HEIGHT_CM

    above_world_m = relative_cm_to_world_m(home_xyz_m, above_cm)
    target_world_m = relative_cm_to_world_m(home_xyz_m, target_cm)

    print()
    print("--------------------------------------------------")
    print(f"Moving to {name}")
    print(f"Home is treated as: [0, 0, 0]")
    print(f"Above relative cm: {above_cm}")
    print(f"Target relative cm: {target_cm}")
    print(f"Above world meters: {above_world_m}")
    print(f"Target world meters: {target_world_m}")
    print("--------------------------------------------------")

    ok = move_to_xyz(
        robot,
        ik_solver,
        above_world_m,
        name=f"above_{name}"
    )

    if not ok:
        return

    ok = move_to_xyz(
        robot,
        ik_solver,
        target_world_m,
        name=name
    )

    if not ok:
        return

    print(f"Finished moving to {name}.")


def print_current_ee_relative(robot, ik_solver, home_xyz_m):
    pose = get_current_ee_pose(robot, ik_solver)
    current_xyz_m = pose[:3, 3]
    relative_xyz_m = current_xyz_m - home_xyz_m

    print()
    print("Current world XYZ meters:")
    print(current_xyz_m)

    print()
    print("Current relative XYZ centimeters from home:")
    print(relative_xyz_m / CM_TO_M)


def print_menu():
    print()
    print("Commands:")
    print("  sethome      -> set current gripper position as (0, 0, 0)")
    print("  home         -> show current saved home origin")
    print("  c0 to c8     -> go to tic tac toe cell")
    print("  p1 to p5     -> go to pick position")
    print("  j            -> print current joint angles")
    print("  ee           -> print current XYZ relative to home")
    print("  q            -> quit")
    print()
    print("Examples:")
    print("  sethome")
    print("  c4")
    print("  p1")
    print()


# ---------------- MAIN ----------------

def main():
    config = SOFollowerRobotConfig(
        port=PORT,
        id=ROBOT_ID,
        use_degrees=True,
    )

    robot = SOFollower(config)
    robot.connect()
    print("Follower connected.")

    ik_solver = RobotKinematics(
        urdf_path=URDF_PATH,
        target_frame_name=TARGET_FRAME,
        joint_names=JOINTS,
    )

    # Set current end-effector position as home/origin
    home_pose = get_current_ee_pose(robot, ik_solver)
    home_xyz_m = home_pose[:3, 3].copy()

    print()
    print("Current gripper position has been set as HOME = (0, 0, 0).")
    print("Home world XYZ meters:")
    print(home_xyz_m)

    try:
        print_menu()

        while True:
            cmd = input("Enter command: ").lower().strip()

            if cmd == "q":
                break

            elif cmd == "sethome":
                home_pose = get_current_ee_pose(robot, ik_solver)
                home_xyz_m = home_pose[:3, 3].copy()

                print()
                print("New HOME set.")
                print("This position is now relative coordinate (0, 0, 0).")
                print("Home world XYZ meters:")
                print(home_xyz_m)

            elif cmd == "home":
                print()
                print("Saved HOME world XYZ meters:")
                print(home_xyz_m)
                print("This is treated as relative coordinate [0, 0, 0].")

            elif cmd == "j":
                q = get_joint_positions(robot)
                print_joint_pose("Current joint angles:", q)

            elif cmd == "ee":
                print_current_ee_relative(
                    robot,
                    ik_solver,
                    home_xyz_m
                )

            elif cmd.startswith("c"):
                try:
                    cell_num = int(cmd[1:])
                except ValueError:
                    print("Invalid cell command. Use c0, c1, ..., c8.")
                    continue

                if cell_num not in CELL_POSITIONS_CM:
                    print("Invalid cell number. Use c0 to c8.")
                    continue

                move_to_relative_position(
                    robot,
                    ik_solver,
                    home_xyz_m,
                    CELL_POSITIONS_CM[cell_num],
                    name=f"cell_{cell_num}",
                )

            elif cmd.startswith("p"):
                try:
                    pick_num = int(cmd[1:])
                except ValueError:
                    print("Invalid pick command. Use p1, ..., p5.")
                    continue

                if pick_num not in PICK_POSITIONS_CM:
                    print("Invalid pick number. Use p1 to p5.")
                    continue

                move_to_relative_position(
                    robot,
                    ik_solver,
                    home_xyz_m,
                    PICK_POSITIONS_CM[pick_num],
                    name=f"pick_{pick_num}",
                )

            else:
                print("Invalid command.")
                print_menu()

    finally:
        robot.disconnect()
        print("Follower disconnected.")


if __name__ == "__main__":
    main()
