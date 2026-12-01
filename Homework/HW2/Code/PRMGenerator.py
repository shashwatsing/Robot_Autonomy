import Franka
import numpy as np
import random
import pickle
import RobotUtil as rt
import time

random.seed(13)

#Initialize robot object
mybot=Franka.FrankArm()

#Create environment obstacles - # these are blocks in the environment/scene (not part of robot) 
pointsObs=[]
axesObs=[]

envpoints, envaxes = rt.BlockDesc2Points(rt.rpyxyz2H([0,0.,0.],[0.1,0,1.0]),[1.3,1.4,0.1])
pointsObs.append(envpoints), axesObs.append(envaxes)

envpoints, envaxes = rt.BlockDesc2Points(rt.rpyxyz2H([0,0.,0.],[0.1,-0.65,0.475]),[1.3,0.1,0.95])
pointsObs.append(envpoints), axesObs.append(envaxes)

envpoints, envaxes = rt.BlockDesc2Points(rt.rpyxyz2H([0,0.,0.],[0.1, 0.65,0.475]),[1.3,0.1,0.95])
pointsObs.append(envpoints), axesObs.append(envaxes)

envpoints, envaxes = rt.BlockDesc2Points(rt.rpyxyz2H([0,0.,0.],[-0.5, 0, 0.475]),[0.1,1.2,0.95])
pointsObs.append(envpoints), axesObs.append(envaxes)

# Central block ahead of the robot
envpoints, envaxes = rt.BlockDesc2Points(rt.rpyxyz2H([0,0.,0.],[0.45, 0, 0.25]),[0.5,0.4,0.5])
pointsObs.append(envpoints), axesObs.append(envaxes)

prmVertices=[] # list of vertices
prmEdges=[] # adjacency list (undirected graph)
start = time.time()

# TODO: Create PRM - generate collision-free vertices
# joint 6 and 7 are not planned for motion, so we will fix them to a constant value.
q6_fix = np.pi-np.pi/6
q7_fix = 0

# Collision check along the edge
def EdgeInCollision(q1, q2, resolution=0.1):
    q1 = np.array(q1)
    q2 = np.array(q2)
    n = int(np.ceil(np.linalg.norm(q2-q1)/resolution)) # number of steps to interpolate
    for i in np.linspace(0, 1, n+1)[1:-1]: # skip the first and last points (q1 and q2)
        if mybot.DetectCollision(q1 + i*(q2-q1), pointsObs, axesObs):
            return True
    return False

# TODO: Fill in the following function using prmVertices and prmEdges to store the graph. 
# The code at the end saves the graph into a python pickle file.
def PRMGenerator():
    global prmVertices
    global prmEdges
    global pointsObs
    global axesObs
    
    pointsObs = np.array(pointsObs)
    axesObs = np.array(axesObs)
    
    while len(prmVertices)<1000:
        # sample random poses
        # print(len(prmVertices))
        q = mybot.SampleRobotConfig()
        q[5] = q6_fix
        q[6] = q7_fix

        #keep only collision-free poses
        if mybot.DetectCollision(q, pointsObs, axesObs):
            continue

        #Connect to every existing vertex within 2rad whose edge is collision free
        prmVertices.append(q)
        prmEdges.append([])
        idx = len(prmVertices)-1
        for j in range(idx):
            if np.linalg.norm(np.array(q)-np.array(prmVertices[j]))<2.0:
                if not EdgeInCollision(q, prmVertices[j]):
                    prmEdges[idx].append(j)
                    prmEdges[j].append(idx)
        # print(len(prmVertices), "vertices, ", len(prmEdges), "edges")


    #Save the PRM such that it can be run by PRMQuery.py
    f = open("myPRM.p", 'wb')
    pickle.dump(prmVertices, f)
    pickle.dump(prmEdges, f)
    pickle.dump(pointsObs, f)
    pickle.dump(axesObs, f)
    f.close()

if __name__ == "__main__":

    # Call the PRM Generator function and generate a graph
    PRMGenerator()

    print("\n", "Vertices: ", len(prmVertices),", Time Taken: ", time.time()-start)