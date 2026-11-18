import numpy as np
import matplotlib.pyplot as plt
from roboticstoolbox import ET2

# Longitudes de los eslabones
L1 = 0.6
L2 = 0.4

# Modelo del manipulador 2R
robot = (
    ET2.R()
    * ET2.tx(L1)
    * ET2.R()
    * ET2.tx(L2)
)

# Configuraciones articulares
configuraciones = {
    "A": [0, 0],
    "B": [30, 45],
    "C": [60, -30],
    "D": [90, 90]
}

# Crear figura con cuatro gráficos
fig, axes = plt.subplots(2, 2, figsize=(10, 10))

for ax, (nombre, angulos) in zip(axes.flat, configuraciones.items()):

    # Convertir grados a radianes
    q1, q2 = np.deg2rad(angulos)

    # Cinemática directa
    T = robot.fkine([q1, q2])

    # Posiciones de las articulaciones
    x0, y0 = 0, 0

    x1 = L1 * np.cos(q1)
    y1 = L1 * np.sin(q1)

    x2 = x1 + L2 * np.cos(q1 + q2)
    y2 = y1 + L2 * np.sin(q1 + q2)

    # Orientación
    phi = q1 + q2

    # Mostrar resultados
    print(f"\nConfiguración {nombre}")
    print("Ángulos:", angulos)
    print("Transformación homogénea:")
    print(T)
    print(f"X = {x2:.4f} m")
    print(f"Y = {y2:.4f} m")
    print(f"Orientación = {np.rad2deg(phi):.2f} grados")

    # Dibujar manipulador
    ax.plot(
        [x0, x1, x2],
        [y0, y1, y2],
        "o-",
        linewidth=3,
        markersize=8
    )

    ax.set_title(f"Configuración {nombre}: {angulos}°")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)

plt.tight_layout()
plt.show()
