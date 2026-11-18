import numpy as np
import matplotlib.pyplot as plt

# Longitudes de los eslabones
L1 = 0.6
L2 = 0.4

# Límites del espacio de trabajo
r_min = abs(L1 - L2)
r_max = L1 + L2

# Ángulo para generar las circunferencias
theta = np.linspace(0, 2*np.pi, 500)

# Crear figura
plt.figure(figsize=(7, 7))

# Límite exterior
plt.plot(
    r_max * np.cos(theta),
    r_max * np.sin(theta),
    label="Límite exterior"
)

# Límite interior
plt.plot(
    r_min * np.cos(theta),
    r_min * np.sin(theta),
    label="Límite interior"
)

# Configuración de la gráfica
plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Espacio de trabajo del manipulador 2R")
plt.axis("equal")
plt.grid(True)
plt.legend()

plt.show()

# Mostrar resultados
print("Espacio de trabajo:")
print(f"Radio mínimo: {r_min:.2f} m")
print(f"Radio máximo: {r_max:.2f} m")
