import cv2
import torch

class MultiVideoVehicleCounter:
    def __init__(self, sources):
        """
        sources: list of four video file paths or camera indices
        """
        assert len(sources) == 4, "Provide exactly four video sources"
        self.caps = [cv2.VideoCapture(src) for src in sources]
        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck for COCO

    def count_vehicles(self):
        """
        Returns a list: [count_dir1, count_dir2, count_dir3, count_dir4]
        """
        counts = []
        for cap in self.caps:
            ret, frame = cap.read()
            if not ret:
                counts.append(0)
                continue
            results = self.model(frame)
            detected = results.pred[0][:, -1].cpu().numpy()
            count = sum([1 for c in detected if int(c) in self.vehicle_classes])
            counts.append(count)
        return counts

    def release(self):
        for cap in self.caps:
            cap.release()