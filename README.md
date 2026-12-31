# ROS2 Launch Doctor

Finds and repairs broken ROS2 launches, then verifies each fix at runtime.

## How it works
1. Builds and launches the workspace in an isolated container
2. Checks nodes, topics, QoS, transforms and logs
3. Sends the evidence to an LLM, which proposes a patch
4. Applies it to a copy and relaunches
5. Keeps the fix only if every check passes

## Results
4 planted faults (topic, QoS, missing dependency, TF frame),
3 runs each: 11/12 fixed. A logs-only single attempt also
fixed 11/12.

## Run
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt google-genai pyyaml
    docker build -t ros2-launch-doctor:humble .
    # add your API key to .env (name is in doctor/llm.py)
    python -m doctor.loop --scenario fixtures/topic_mismatch --max-retries 3
    streamlit run dashboard/app.py

## Limitations
Tested only on a small demo package.

## Tests
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests

Needs pytest and PyYAML. The variable stops a locally installed
ROS2 from loading its own pytest plugins.

## Future work
- Faults that combine two problems in one workspace
- Testing on ROS2 packages beyond the demo
