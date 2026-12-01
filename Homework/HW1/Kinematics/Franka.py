import numpy as np
import RobotUtil as rt
import math

class FrankArm:
    def __init__(self):
        # Robot descriptor taken from URDF file (rpy xyz for each rigid link transform) - NOTE: don't change
        self.Rdesc = [
            [0, 0, 0, 0., 0, 0.333],  # From robot base to joint1
            [-np.pi/2, 0, 0, 0, 0, 0],
            [np.pi/2, 0, 0, 0, -0.316, 0],
            [np.pi/2, 0, 0, 0.0825, 0, 0],
            [-np.pi/2, 0, 0, -0.0825, 0.384, 0],
            [np.pi/2, 0, 0, 0, 0, 0],
            [np.pi/2, 0, 0, 0.088, 0, 0],
            [0, 0, 0, 0, 0, 0.107]  # From joint5 to end-effector center
        ]

        # Define the axis of rotation for each joint
        self.axis = [
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1]
        ]

        # Set base coordinate frame as identity - NOTE: don't change
        self.Tbase = [[1, 0, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]]

        # Initialize matrices - NOTE: don't change this part
        self.Tlink = []  # Transforms for each link (const)
        self.Tjoint = []  # Transforms for each joint (init eye)
        self.Tcurr = []  # Coordinate frame of current (init eye)
        
        for i in range(len(self.Rdesc)):
            self.Tlink.append(rt.rpyxyz2H(
                self.Rdesc[i][0:3], self.Rdesc[i][3:6]))
            self.Tcurr.append([[1, 0, 0, 0], [0, 1, 0, 0],
                              [0, 0, 1, 0.], [0, 0, 0, 1]])
            self.Tjoint.append([[1, 0, 0, 0], [0, 1, 0, 0],
                               [0, 0, 1, 0.], [0, 0, 0, 1]])

        self.Tlinkzero = rt.rpyxyz2H(self.Rdesc[0][0:3], self.Rdesc[0][3:6])

        self.Tlink[0] = np.matmul(self.Tbase, self.Tlink[0])

        # initialize Jacobian matrix
        self.J = np.zeros((6, 7))

        self.q = [0., 0., 0., 0., 0., 0., 0.]
        self.ForwardKin([0., 0., 0., 0., 0., 0., 0.])

    def ForwardKin(self, ang):
        '''
        inputs: joint angles
        outputs: joint transforms for each joint, Jacobian matrix
        '''

        self.q[0:-1] = ang
        # print("Length of ang: ", len(ang))

        # Compute current joint and end effector coordinate frames (self.Tjoint). Remember that not all joints rotate about the z axis!
        for i in range(len(self.Rdesc)):
            self.Tjoint[i] = rt.MatrixExp(self.axis[i], self.q[i])

            if i == 0:
                self.Tcurr[i] = np.matmul(self.Tlink[i], self.Tjoint[i])
            else:
                self.Tcurr[i] = np.matmul(self.Tcurr[i-1], np.matmul(self.Tlink[i], self.Tjoint[i]))

        # Compute the effect of velocity (jacobian)

        p = self.Tcurr[-1][0:3, 3]
        for i in range(7):
            z = self.Tcurr[i][0:3, 2]
            p_i = self.Tcurr[i][0:3, 3]
            self.J[0:3, i] = np.cross(z, (p - p_i))
            self.J[3:6, i] = z   


        return self.Tcurr, self.J

    def IterInvKin(self, ang, TGoal, x_eps=1e-3, r_eps=1e-3):
        '''
        inputs: starting joint angles (ang), target end effector pose (TGoal)

        outputs: computed joint angles to achieve desired end effector pose, 
        Error in your IK solution compared to the desired target
        '''

        W = np.diag([1, 1, 100, 100, 1, 1, 100])
        C = np.diag([1000000, 1000000, 1000000, 1000, 1000, 1000])

        Winv = np.linalg.inv(W)
        Cinv = np.linalg.inv(C)

        self.q[0:-1] = ang

        Err = np.zeros(6)

        for _ in range(200):
            self.ForwardKin(self.q[0:-1])
            Tcurr = self.Tcurr[-1]

            # Position error
            Err[0:3] = TGoal[0:3, 3] - Tcurr[0:3, 3]

            # Orientation error
            R_err = np.matmul(TGoal[0:3, 0:3], Tcurr[0:3, 0:3].T)
            axis, ang_err = rt.R2axisang(np.clip(R_err, -1, 1))
            Err[3:6] = np.multiply(axis, ang_err)

            if np.linalg.norm(Err[0:3]) < x_eps and np.linalg.norm(Err[3:6]) < r_eps:
                break

            # Clamp the step so the Jacobian linearization stays valid
            Step = np.copy(Err)
            if np.linalg.norm(Step[0:3]) > 0.01:
                Step[0:3] = 0.01*Step[0:3]/np.linalg.norm(Step[0:3])
            if ang_err > 0.05:
                Step[3:6] = np.multiply(axis, 0.05)
            
            # Damped least squares: dq = Winv J^T (J Winv J^T + Cinv)^-1 Step
            JWinvJT = np.matmul(np.matmul(self.J, Winv), self.J.T)
            dq = np.matmul(np.matmul(Winv, self.J.T),
                           np.matmul(np.linalg.inv(JWinvJT + Cinv), Step))

            self.q[0:-1] = np.add(self.q[0:-1], dq)

        return self.q[0:-1], Err
