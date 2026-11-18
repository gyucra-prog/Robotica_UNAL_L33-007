import numpy as np
import matplotlib.pyplot as plt

# Longitudes de los eslabones
L1 = 0.6
L2 = 0.4

# Posición objetivo
xd = 1.00
yd = 0.40

# Cálculo del coseno de q2
c2 = (
    xd**2 + yd**2 - L1**2 - L2**2
) / (2 * L1 * L2)

if abs(c2) > 1:
    print("Posición no alcanzable")

else:
    # Dos soluciones para q2
    q2_a = np.arccos(c2)
    q2_b = -np.arccos(c2)

    soluciones = []

    for q2 in [q2_a, q2_b]:

        q1 = (
            np.arctan2(yd, xd)
            - np.arctan2(
                L2 * np.sin(q2),
                L1 + L2 * np.cos(q2)
            )
        )

        soluciones.append([q1, q2])

    # Verificación mediante cinemática directa
    for i, (q1, q2) in enumerate(soluciones):

        x = (
            L1 * np.cos(q1)
            + L2 * np.cos(q1 + q2)
        )

        y = (
            L1 * np.sin(q1)
            + L2 * np.sin(q1 + q2)
        )

        error = np.hypot(xd - x, yd - y)

        print(f"\nSolución {i+1}")
        print("Articulaciones [°]:",
              np.rad2deg([q1, q2]))
        print(f"Posición: ({x:.4f}, {y:.4f})")
        print(f"Error: {error:.8f} m")

    # Representación de las dos configuraciones
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    for i, (q1, q2) in enumerate(soluciones):

        x1 = L1 * np.cos(q1)
        y1 = L1 * np.sin(q1)

        x2 = x1 + L2 * np.cos(q1 + q2)
        y2 = y1 + L2 * np.sin(q1 + q2)

        axes[i].plot(
            [0, x1, x2],
            [0, y1, y2],
            'o-',
            linewidth=3
        )

        axes[i].plot(xd, yd, 'rx', markersize=10)

        axes[i].set_title(f"Solución {i+1}")
        axes[i].set_xlabel("X [m]")
        axes[i].set_ylabel("Y [m]")
        axes[i].axis("equal")
        axes[i].grid(True)

    plt.tight_layout()
    plt.show()
