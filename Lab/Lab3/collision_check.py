import Franka
import Environment as env

arm = Franka.FrankArm()
names, pointsObs, axesObs = env.build_obstacles()
print(len(pointsObs), "obstacles")

home  = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]   # starter's first waypoint
reach = [1.3, 0.6, 0.0, -1.6, 0.0, 2.2, 0.8]    # arm swung into the left shelf

print("home  in collision:", arm.DetectCollision(home, pointsObs, axesObs))
print("reach in collision:", arm.DetectCollision(reach, pointsObs, axesObs))

arm.PlotCollisionBlockPoints(home, pointsObs)
arm.PlotCollisionBlockPoints(reach, pointsObs)
