# Project: ROS2 Launch Doctor
An agent that diagnoses a broken ROS2 workspace, patches it,
relaunches, and verifies the fix. Roll back failed patches.

## Stack
ROS2 Humble in Docker, Python. No Gazebo.

## Rules
- Show a plan and wait for my approval before editing.
- Change only the files the task needs.
- Never change the UI, data formats or dependencies without asking.
- No rewrites or refactors unless asked.
- Never fake results or hardcode test outputs.
- Run tests after each change and report the real output.
- Update HANDOFF.md after every finished step.
