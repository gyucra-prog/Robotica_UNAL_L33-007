import numpy as np
import matplotlib.pyplot as plt
from roboticstoolbox.tools.trajectory import jtraj

# Configuraciones articulares
q0 = np.deg2rad([0, 0])
qf = np.deg2rad([60, -45])

# Tiempo de movimiento
T = 3.0
t = np.linspace(0, T, 251)

# Generación de trayectoria
traj = jtraj(q0, qf, t)

q = traj.q
qd = traj.qd
qdd = traj.qdd

print("\nResultados del movimiento:")
print("Tiempo total:", T, "s")

print("Velocidad máxima articulación 1:",
      np.rad2deg(np.max(np.abs(qd[:, 0]))), "°/s")

print("Velocidad máxima articulación 2:",
      np.rad2deg(np.max(np.abs(qd[:, 1]))), "°/s")

print("Aceleración máxima articulación 1:",
      np.rad2deg(np.max(np.abs(qdd[:, 0]))), "°/s²")

print("Aceleración máxima articulación 2:",
      np.rad2deg(np.max(np.abs(qdd[:, 1]))), "°/s²")

# Gráficas articulares
fig, axes = plt.subplots(3, 1, figsize=(8, 9))

datos = [q, qd, qdd]

titulos = [
    "Posiciones articulares",
    "Velocidades articulares",
    "Aceleraciones articulares"
]

unidades = [
    "Posición [°]",
    "Velocidad [°/s]",
    "Aceleración [°/s²]"
]

for ax, valores, titulo, unidad in zip(
    axes, datos, titulos, unidades
):
    ax.plot(
        t,
        np.rad2deg(valores[:, 0]),
        label="Articulación 1"
    )

    ax.plot(
        t,
        np.rad2deg(valores[:, 1]),
        label="Articulación 2"
    )

    ax.set_title(titulo)
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel(unidad)
    ax.grid(True)
    ax.legend()

plt.tight_layout()
plt.show()

# Trayectoria cartesiana
L1 = 0.6
L2 = 0.4

q1 = q[:, 0]
q2 = q[:, 1]

x = L1*np.cos(q1) + L2*np.cos(q1 + q2)
y = L1*np.sin(q1) + L2*np.sin(q1 + q2)

plt.figure(figsize=(7, 7))

plt.plot(x, y, label="Trayectoria cartesiana")
plt.scatter(x[0], y[0], label="Inicio")
plt.scatter(x[-1], y[-1], label="Final")

plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Trayectoria del efector final")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.show()
