import numpy as np
import matplotlib.pyplot as plt

L1 = 0.6
L2 = 0.4

q1 = np.deg2rad(30)
q2 = np.deg2rad(45)

# Jacobiano de posición
J = np.array([
    [
        -L1*np.sin(q1)-L2*np.sin(q1+q2),
        -L2*np.sin(q1+q2)
    ],
    [
        L1*np.cos(q1)+L2*np.cos(q1+q2),
        L2*np.cos(q1+q2)
    ]
])

print("Jacobiano:")
print(J)

print("\nDeterminante:")
print(np.linalg.det(J))

# Representación de configuraciones singulares
configuraciones = [
    (0, 0),
    (0, 180),
    (0, -180)
]

fig, axes = plt.subplots(1, 3, figsize=(13, 5))

for i, (q1_deg, q2_deg) in enumerate(configuraciones):

    q1 = np.deg2rad(q1_deg)
    q2 = np.deg2rad(q2_deg)

    # Posición de la primera articulación
    x1 = L1 * np.cos(q1)
    y1 = L1 * np.sin(q1)

    # Posición del efector final
    x2 = x1 + L2 * np.cos(q1 + q2)
    y2 = y1 + L2 * np.sin(q1 + q2)

    # Primer eslabón: azul
    axes[i].plot(
        [0, x1], [0, y1],
        color='blue',
        marker='o',
        linewidth=4,
        label='Eslabón 1 (q1)'
    )

    # Segundo eslabón: rojo
    axes[i].plot(
        [x1, x2], [y1, y2],
        color='red',
        marker='o',
        linewidth=4,
        label='Eslabón 2 (q2)'
    )

    # Base y efector final
    axes[i].scatter(0, 0, color='black', s=60, zorder=5)
    axes[i].scatter(x2, y2, color='green', s=70, zorder=5)

    axes[i].set_title(
        f"Configuración {i+1}\nq1={q1_deg}°, q2={q2_deg}°"
    )
    axes[i].set_xlabel("X [m]")
    axes[i].set_ylabel("Y [m]")
    axes[i].axis("equal")
    axes[i].grid(True)

# Leyenda común
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2)

plt.suptitle("Configuraciones singulares del manipulador 2R")
plt.tight_layout(rect=[0, 0.12, 1, 0.93])
plt.show()

# Evaluación del determinante
q2_values = np.linspace(-np.pi, np.pi, 400)

det_values = L1*L2*np.sin(q2_values)

plt.figure(figsize=(8, 5))

plt.plot(
    np.rad2deg(q2_values),
    det_values
)

plt.axhline(0, color='black', linestyle='--')

plt.xlabel("q2 [grados]")
plt.ylabel("Determinante del Jacobiano")
plt.title("Determinante del Jacobiano")
plt.grid(True)
plt.show()
