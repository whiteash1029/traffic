import traci

class SUMOController:
    def __init__(self, sumo_cfg, port=8813):
        self.sumo_cfg = sumo_cfg
        self.port = port

    def start(self):
        import subprocess
        import time
        subprocess.Popen(['sumo-gui', '-c', self.sumo_cfg, '--remote-port', str(self.port)])
        time.sleep(2)
        traci.init(self.port)

    def set_phase(self, tls_id, phase):
        # Set traffic light phase by index
        traci.trafficlight.setPhase(tls_id, phase)

    def get_state(self, tls_id):
        # Example: returns current phase
        return traci.trafficlight.getPhase(tls_id)

    def close(self):
        traci.close()