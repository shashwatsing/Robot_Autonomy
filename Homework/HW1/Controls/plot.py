import numpy as np, matplotlib.pyplot as plt

cases = [('force_control.csv', 'impedance_control.csv', 'Force vs Time: Fixed Whiteboard', 'fixed_whiteboard.png'),
         ('force_control2.csv', 'impedance_control2.csv', 'Force vs Time: Oscillating Whiteboard', 'oscillating_whiteboard.png')]

for force_file, impedance_file, title, png_file in cases:
    f = np.loadtxt(force_file, delimiter=',')
    i = np.loadtxt(impedance_file, delimiter=',')
    plt.figure()
    plt.plot(f[:,0], f[:,1], label='Force control')
    plt.plot(i[:,0], i[:,1], label='Impedance control')
    plt.axhline(15, ls='--', c='gray', label='15 N target')
    plt.xlabel('Time (s)'); plt.ylabel('Force (N)'); plt.title(title)
    plt.legend()
    plt.savefig(png_file, dpi=200, bbox_inches='tight')

plt.show()
