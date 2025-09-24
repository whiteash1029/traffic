from detection.vehicle_counter import MultiVideoVehicleCounter
from sumo.controller import SUMOController

class TrafficEnv:
    def __init__(self, video_sources, sumo_cfg, tls_id, n_actions):
        self.detector = MultiVideoVehicleCounter(video_sources)
        self.sumo = SUMOController(sumo_cfg)
        self.tls_id = tls_id
        self.n_actions = n_actions

    def reset(self):
        self.sumo.start()
        # Optionally reset SUMO simulation to initial state
        # traci.load(["-c", self.sumo.sumo_cfg])
        state = self.detector.count_vehicles()
        return state

    def step(self, action):
        self.sumo.set_phase(self.tls_id, action)
        # Wait for simulation to advance (e.g., 10 sim seconds)
        for _ in range(10):
            import traci
            traci.simulationStep()
        next_state = self.detector.count_vehicles()
        # Define reward (e.g., negative total vehicles)
        reward = -sum(next_state)
        done = False  # Define your terminal condition
        return next_state, reward, done

    def close(self):
        self.sumo.close()
        self.detector.release()