import numpy as np 
"x means state vector: It's X position, Y position, horizontal & vertical velocity"
""" F mean motion model : F describes how the object's state changes from one frame to the next.  
for instance:
    Position = (100,200), Velocity = (5, 2)
    New X = 100 + 5 = 105, New Y = 200 + 2 = 202
"""
""" P uncertainty of x:  How uncertain the kalman filter is about its estimated state x.
     Or we can say How uncertain am I about my current estimate?
"""
""" Q means process noise: Q represent uncertainty in your motion model
    For instance: A real car does not always move with same velocity. It stops, accelerate etc.
    Kalman prediction: 
    car moves from X = 100 to X = 105
    Actual movement:
    car moves from X = 100 to X = 108
"""
"H mean which part of x we measure: or H determines which parts of the state can be observed by the detector"
" R measurement noise: how noisy the detector is"

class KalmanFilter(object):
    def __init__(self, F, H, Q, R, x0, P0):
        self.F = np.asarray(F, dtype=float)
        self.H = np.asarray(H, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        
    
    def predict(self):
        """Move the state forward one step. Uncertainty grows"""
        self.x = self.F.dot(self.x)
        self.P = self.F.dot(self.P).dot(self.F.T) + self.Q
        return self.x
    
    def update(self, z):
        """Blend in a measurement z (z mean actual measurement we get from YOLO) new = guess + K (z - H* guess)"""
        z = np.asarray(z, dtype=float)
        surprise = z - self.H.dot(self.x) # measurement - guess
        S = self.H.dot(self.P).dot(self.H.T) + self.R #total doubt
        K = self.P.dot(self.H.T).dot(np.linalg.inv(S)) # trust dial (matrix form)
        self.x = self.x + K.dot(surprise)
        I = np.eye(self.P.shape[0])
        self.P = (I - K.dot(self.H)).dot(self.P)    # more confident now
        self.P = (self.P + self.P.T) / 2.0      # keep P symmetric
        return self.x
    
def point_tracker(x, y, dt=1.0, meas_noise=8.0, process_noise=0.5):
    """State [x, y, vx, vy]; measures x, y"""
    F = np.eye(4)
    F[0, 2] = dt
    F[1, 3] = dt
    H = np.zeros((2, 4))
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    Q = process_noise * np.eye(4)
    R =  (meas_noise ** 2) * np.eye(2)
    P0 = 500.0 * np.eye(4)
    return KalmanFilter(F, H, Q, R, [x, y, 0, 0], P0)

def box_tracker(cx, cy, w, h, dt=1.0, meas_noise=8.0, process_noise=0.5):
    """State [cx, cy, w, h, vcx, vcy, vw]; measure cx, cy, w, h"""
    F = np.eye(8)
    for i in range(4):
        F[i, i + 4] = dt        # position += speed * dt
    H = np.zeros((4, 8))
    H[:, :4] = np.eye(4)        # we only see the first four numbers
    Q = process_noise * np.eye(8)
    R = (meas_noise ** 2) * np.eye(4)
    P0 = np.diag([10.0, 10.0, 10.0, 10.0, 1000.0, 1000.0, 1000.0, 1000.0])
    return KalmanFilter(F, H, Q, R, [cx, cy, w, h, 0, 0, 0, 0], P0)


if __name__ == "__main__":
    kf = box_tracker(100, 100, 50, 80)
    for t in range(1, 21):
        kf.predict()
        kf.update([100 + 5 * t, 100, 50, 80])
    print(kf.x.round(2)) # except x[0] near 200, x[4] near 5, other speeds near 0