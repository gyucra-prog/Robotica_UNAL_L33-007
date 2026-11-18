import numpy as np
import matplotlib.pyplot as plt
from roboticstoolbox.tools.trajectory import jtraj

# Longitudes del manipulador
L1 = 0.6
L2 = 0.4

# Configuraciones articulares intermedias [grados]
puntos = np.array([
    [0, 0],
    [45, -60],
    [90, -30],
    [45, 60],
    [0, 90],
    [-45, 45],
    [0, 0]
])

# Convertir a radianes
puntos = np.deg2rad(puntos)

# Tiempo por segmento
T_segmento = 2.0
muestras = 101

# Generar trayectoria completa
q_total = []
qd_total = []
qdd_total = []
t_total = []

tiempo_acumulado = 0

for i in range(len(puntos) - 1):

    t = np.linspace(0, T_segmento, muestras)

    traj = jtraj(
        puntos[i],
        puntos[i + 1],
        t
    )

    # Evitar duplicar los puntos de unión
    inicio = 0 if i == 0 else 1

    q_total.extend(traj.q[inicio:])
    qd_total.extend(traj.qd[inicio:])
    qdd_total.extend(traj.qdd[inicio:])

    t_total.extend(
        tiempo_acumulado + t[inicio:]
    )

    tiempo_acumulado += T_segmento

# Convertir a arrays
q = np.array(q_total)
qd = np.array(qd_total)
qdd = np.array(qdd_total)
t = np.array(t_total)

# Gráficas articulares
fig, axes = plt.subplots(3, 1, figsize=(10, 10))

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

# Cinemática directa para toda la trayectoria
q1 = q[:, 0]
q2 = q[:, 1]

x = L1*np.cos(q1) + L2*np.cos(q1 + q2)
y = L1*np.sin(q1) + L2*np.sin(q1 + q2)

# Posiciones cartesianas de los puntos intermedios
q1_p = puntos[:, 0]
q2_p = puntos[:, 1]

x_p = L1*np.cos(q1_p) + L2*np.cos(q1_p + q2_p)
y_p = L1*np.sin(q1_p) + L2*np.sin(q1_p + q2_p)

# Gráfica cartesiana
plt.figure(figsize=(8, 8))

plt.plot(
    x, y,
    label="Trayectoria del efector final"
)

plt.plot(
    x_p, y_p,
    "ro--",
    label="Puntos intermedios"
)

plt.scatter(x[0], y[0], color="green", s=80, label="Inicio")
plt.scatter(x[-1], y[-1], color="black", s=80, label="Final")

plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Trayectoria compleja del manipulador 2R")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.show()
