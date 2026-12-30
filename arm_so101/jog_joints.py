"""Jog the SO101 one joint at a time from the keyboard and print its pose.

Use this to find joint angles and to check that every motor responds.
"""
import sys
import time
import termios
import tty
import numpy as np

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


PORT = "/dev/ttyACM0"
ROBOT_ID = "test_follower"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

STEP_DEG = 2.0
DELAY = 0.05


def get_key():
    """Read one keyboard key without pressing Enter."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setraw(fd)
        key = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    return key


def get_positions(robot):
    obs = robot.get_observation()
    return np.array([obs[f"{joint}.pos"] for joint in JOINTS], dtype=float)


def send_positions(robot, positions):
    robot.send_action({
        f"{joint}.pos": float(positions[i])
        for i, joint in enumerate(JOINTS)
    })


def print_pose(name, positions):
    print()
    print(f"{name} = [")
    for i, joint in enumerate(JOINTS):
        comma = "," if i < len(JOINTS) - 1 else ""
        print(f"    {positions[i]:.2f}{comma}   # {joint}")
    print("]")
    print()


def main():
    config = SOFollowerRobotConfig(port=PORT, id=ROBOT_ID, use_degrees=True)
    robot = SOFollower(config)
    robot.connect()

    print("Follower connected.")
    print()
    print("Controls:")
    for i, joint in enumerate(JOINTS, 1):
        print(f"  {i} = {joint}")
    print()
    print("  w = move selected motor forward")
    print("  s = move selected motor backward")
    print("  p = print current pose")
    print("  h = print pose as home")
    print("  q = quit")
    print()

    selected = 0
    positions = get_positions(robot)
    send_positions(robot, positions)

    print(f"Selected motor: 1 - {JOINTS[selected]}")
    print_pose("current_pose", positions)

    try:
        while True:
            key = get_key()

            if key in ["1", "2", "3", "4", "5", "6"]:
                selected = int(key) - 1
                print(f"\nSelected motor: {key} - {JOINTS[selected]}")
            elif key in ["w", "s"]:
                positions[selected] += STEP_DEG if key == "w" else -STEP_DEG
                send_positions(robot, positions)
                print(f"{JOINTS[selected]} = {positions[selected]:.2f}")
            elif key == "p":
                positions = get_positions(robot)
                print_pose("current_pose", positions)
            elif key == "h":
                positions = get_positions(robot)
                print_pose("home", positions)
            elif key == "q":
                print("\nQuitting...")
                break

            time.sleep(DELAY)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        robot.disconnect()
        print("Follower disconnected.")


if __name__ == "__main__":
    main()
