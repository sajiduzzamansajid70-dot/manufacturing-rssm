import csv
import json
import random
from collections import deque

QUEUE_CAPACITY = 3
TIMESTEPS = 200

STATIONS = ["s1", "s2", "s3a", "s3b", "s4"]

ACTIONS = {
    0: "no_action",
    1: "divert_to_3a",
    2: "divert_to_3b",
    3: "expedite_s1",
    4: "expedite_s2",
    5: "expedite_s3a",
    6: "expedite_s3b",
    7: "expedite_s4",
}


def sample_episode_params(config="train"):
    if config == "high_load":
        arrival_rate = random.uniform(0.82, 0.92)
        service_factor = random.uniform(0.85, 0.95)
        failure_prob = random.uniform(0.01, 0.03)
    elif config == "high_failure":
        arrival_rate = random.uniform(0.70, 0.80)
        service_factor = random.uniform(0.95, 1.10)
        failure_prob = random.uniform(0.04, 0.08)
    else:
        arrival_rate = random.uniform(0.68, 0.82)
        service_factor = random.uniform(0.90, 1.15)
        failure_prob = random.uniform(0.01, 0.04)

    service_probs = {
        "s1": min(0.95, random.uniform(0.58, 0.75) * service_factor),
        "s2": min(0.95, random.uniform(0.55, 0.72) * service_factor),
        "s3a": min(0.95, random.uniform(0.48, 0.66) * service_factor),
        "s3b": min(0.95, random.uniform(0.48, 0.66) * service_factor),
        "s4": min(0.95, random.uniform(0.55, 0.72) * service_factor),
    }

    obs_delay = random.choice([0, 1, 2])

    return {
        "arrival_rate": arrival_rate,
        "failure_prob": failure_prob,
        "obs_delay": obs_delay,
        "service_probs": service_probs,
    }


def initial_state():
    state = {}

    for s in STATIONS:
        state[f"q_{s}"] = 0
        state[f"m_{s}"] = 0  # 0 idle, 1 active, 2 repair
        state[f"repair_{s}"] = 0

    return state


def queue_saturation_score(state):
    return sum(state[f"q_{s}"] / QUEUE_CAPACITY for s in STATIONS)


def bottleneck_binary(state):
    return int(any(state[f"q_{s}"] >= QUEUE_CAPACITY for s in STATIONS))


def apply_failures(state, params):
    for s in STATIONS:
        if state[f"repair_{s}"] > 0:
            state[f"repair_{s}"] -= 1
            state[f"m_{s}"] = 2
        else:
            if random.random() < params["failure_prob"]:
                state[f"repair_{s}"] = random.randint(2, 5)
                state[f"m_{s}"] = 2


def can_process(state, station):
    return state[f"repair_{station}"] == 0 and state[f"q_{station}"] > 0


def process_probability(params, station, action):
    base = params["service_probs"][station]

    expedite_action = {
        "s1": 3,
        "s2": 4,
        "s3a": 5,
        "s3b": 6,
        "s4": 7,
    }

    if action == expedite_action.get(station):
        return min(0.98, base + 0.18)

    return base


def move_if_possible(state, from_station, to_station):
    if state[f"q_{from_station}"] > 0 and state[f"q_{to_station}"] < QUEUE_CAPACITY:
        state[f"q_{from_station}"] -= 1
        state[f"q_{to_station}"] += 1
        return True
    return False


def step(state, action, params):
    next_state = state.copy()

    apply_failures(next_state, params)

    # New arrival into station 1
    if random.random() < params["arrival_rate"]:
        if next_state["q_s1"] < QUEUE_CAPACITY:
            next_state["q_s1"] += 1

    # Station 4 completes final output
    if can_process(next_state, "s4"):
        if random.random() < process_probability(params, "s4", action):
            next_state["q_s4"] -= 1
            next_state["m_s4"] = 1
        else:
            next_state["m_s4"] = 0
    elif next_state["repair_s4"] == 0:
        next_state["m_s4"] = 0

    # Station 3a -> Station 4
    if can_process(next_state, "s3a"):
        if random.random() < process_probability(params, "s3a", action):
            moved = move_if_possible(next_state, "s3a", "s4")
            next_state["m_s3a"] = 1 if moved else 0
        else:
            next_state["m_s3a"] = 0
    elif next_state["repair_s3a"] == 0:
        next_state["m_s3a"] = 0

    # Station 3b -> Station 4
    if can_process(next_state, "s3b"):
        if random.random() < process_probability(params, "s3b", action):
            moved = move_if_possible(next_state, "s3b", "s4")
            next_state["m_s3b"] = 1 if moved else 0
        else:
            next_state["m_s3b"] = 0
    elif next_state["repair_s3b"] == 0:
        next_state["m_s3b"] = 0

    # Station 2 -> Station 3a/3b
    if can_process(next_state, "s2"):
        if random.random() < process_probability(params, "s2", action):
            if action == 1:
                target = "s3a"
            elif action == 2:
                target = "s3b"
            else:
                target = "s3a" if next_state["q_s3a"] <= next_state["q_s3b"] else "s3b"

            moved = move_if_possible(next_state, "s2", target)
            next_state["m_s2"] = 1 if moved else 0
        else:
            next_state["m_s2"] = 0
    elif next_state["repair_s2"] == 0:
        next_state["m_s2"] = 0

    # Station 1 -> Station 2
    if can_process(next_state, "s1"):
        if random.random() < process_probability(params, "s1", action):
            moved = move_if_possible(next_state, "s1", "s2")
            next_state["m_s1"] = 1 if moved else 0
        else:
            next_state["m_s1"] = 0
    elif next_state["repair_s1"] == 0:
        next_state["m_s1"] = 0

    return next_state


def get_observed_state(history, obs_delay):
    index = max(0, len(history) - 1 - obs_delay)
    return history[index]


def state_columns(prefix=""):
    cols = []
    for s in STATIONS:
        cols.append(f"{prefix}q_{s}")
    for s in STATIONS:
        cols.append(f"{prefix}m_{s}")
    return cols


def make_row(
    episode_id,
    timestep,
    split_name,
    seed,
    params,
    observed_state,
    true_state,
    action,
    next_state,
):
    row = {
        "split": split_name,
        "episode_id": episode_id,
        "episode_seed": seed,
        "timestep": timestep,
        "obs_delay": params["obs_delay"],
        "arrival_rate": round(params["arrival_rate"], 4),
        "failure_prob": round(params["failure_prob"], 4),
        "service_probs_json": json.dumps(params["service_probs"]),
        "action": action,
        "action_name": ACTIONS[action],
    }

    for s in STATIONS:
        row[f"obs_q_{s}"] = observed_state[f"q_{s}"]
    for s in STATIONS:
        row[f"obs_m_{s}"] = observed_state[f"m_{s}"]

    for s in STATIONS:
        row[f"true_q_{s}"] = true_state[f"q_{s}"]
    for s in STATIONS:
        row[f"true_m_{s}"] = true_state[f"m_{s}"]

    for s in STATIONS:
        row[f"next_q_{s}"] = next_state[f"q_{s}"]
    for s in STATIONS:
        row[f"next_m_{s}"] = next_state[f"m_{s}"]

    for s in STATIONS:
        row[f"repair_remaining_{s}"] = next_state[f"repair_{s}"]

    row["queue_saturation_score"] = queue_saturation_score(next_state)
    row["bottleneck_binary"] = bottleneck_binary(next_state)

    return row


def generate_split(filename, split_name, num_episodes, config, base_seed):
    rows = []

    for episode in range(num_episodes):
        seed = base_seed + episode
        random.seed(seed)

        params = sample_episode_params(config)
        state = initial_state()
        history = deque([state.copy()], maxlen=10)

        for t in range(TIMESTEPS):
            observed_state = get_observed_state(list(history), params["obs_delay"])
            action = random.choice(list(ACTIONS.keys()))

            next_state = step(state, action, params)

            row = make_row(
                episode_id=episode,
                timestep=t,
                split_name=split_name,
                seed=seed,
                params=params,
                observed_state=observed_state,
                true_state=state,
                action=action,
                next_state=next_state,
            )
            rows.append(row)

            state = next_state
            history.append(state.copy())

    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{filename} generated | rows: {len(rows)}")


def main():
    generate_split(
        filename="train.csv",
        split_name="train",
        num_episodes=500,
        config="train",
        base_seed=1000,
    )

    generate_split(
        filename="validation.csv",
        split_name="validation",
        num_episodes=50,
        config="train",
        base_seed=2000,
    )

    generate_split(
        filename="test_normal.csv",
        split_name="test_normal",
        num_episodes=40,
        config="normal",
        base_seed=3000,
    )

    generate_split(
        filename="test_high_load.csv",
        split_name="test_high_load",
        num_episodes=30,
        config="high_load",
        base_seed=4000,
    )

    generate_split(
        filename="test_high_failure.csv",
        split_name="test_high_failure",
        num_episodes=30,
        config="high_failure",
        base_seed=5000,
    )

    print("\nResearch-grade dataset generation complete.")


if __name__ == "__main__":
    main()