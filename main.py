from rl.agent import RLAgent
from rl.environment import TrafficEnv
import traci

def main():
    video_sources = ["video1.mp4", "video2.mp4", "video3.mp4", "video4.mp4"]
    sumo_cfg = "config.sumocfg"
    # tls_id = "your_tls_id"  # SUMO traffic light ID
    tls_ids = ["J1", "J2", "J3", "J4"]  # Example IDs

    n_actions = 4  # Number of signal phases
    num_episodes = 1000
    for tls_id in tls_ids:
        env = TrafficEnv(video_sources, sumo_cfg, tls_id, n_actions)
        agent = RLAgent(state_dim=4, action_dim=n_actions)

        for episode in range(num_episodes):
            state = env.reset()  # This starts SUMO and TraCI
            # Now TraCI is connected, safe to call get_state_for_tls
            tls_state = get_state_for_tls(tls_id)
            done = False
            while not done:
                action = agent.select_action(state)
                next_state, reward, done = env.step(action)
                agent.remember((state, action, reward, next_state, done))
                agent.train_step()
                state = next_state
            agent.update_target()
            print(f"Episode {episode} finished.")

        env.close()

def get_state_for_tls(tls_id):
    # Return the current phase of the traffic light
    import traci
    return traci.trafficlight.getPhase(tls_id)

if __name__ == "__main__":
    main()