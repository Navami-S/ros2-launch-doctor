# ROS2 Launch Doctor: overview
Hackathon: Zyrelyx Global AI Hackathon (agentic AI).
Deadline: Dec 31, 8:45pm IST. Solo developer.
Judging: 35% technical, 25% innovation, 25% utility, 15% demo.

## Problem
ROS2 launch failures are slow to debug.

## Solution
An agent loop: build and launch, read logs and node graph,
propose one patch, relaunch, verify nodes, topics and
transforms, keep the patch or roll back. Retry limit: 3.

## Faults to support (in this order)
Topic name mismatch, QoS mismatch, missing dependency,
bad TF frame.


## Submission rules
- All core code, agent logic and prompts written during the hackathon
- Disclose third-party code, models, datasets and APIs
- No fabricated metrics or demo results
- Deliver: working or inspectable demo, code, architecture notes,
  setup instructions, demo video
  
## Milestones
1. One fault fixed and verified inside Docker, command line only
2. All four fault types, plus a test script with pass/fail
3. Web dashboard: live steps, logs, diff, verdict
4. Deploy
5. Measured results, README, demo video

## Out of scope
Gazebo, databases, user accounts, uploading custom code.
