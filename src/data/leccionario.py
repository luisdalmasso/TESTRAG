from datetime import datetime

# Simulación de datos del leccionario católico
LECCIONES = {
    "2023-10-01": {
        "lectura_1": "Ezequiel 18:25-28",
        "salmo": "Salmo 25:4-5, 6-7, 8-9",
        "lectura_2": "Filipenses 2:1-11",
        "evangelio": "Mateo 21:28-32"
    },
    "2023-10-02": {
        "lectura_1": "Zacarías 8:1-8",
        "salmo": "Salmo 102:16-18, 19-21",
        "lectura_2": "Gálatas 1:6-12",
        "evangelio": "Lucas 10:25-37"
    },
    # Agregar más fechas y lecturas según sea necesario
}

def obtener_lecturas(fecha):
    """Devuelve las lecturas del leccionario para una fecha dada."""
    return LECCIONES.get(fecha, None)

def obtener_lecturas_hoy():
    """Devuelve las lecturas del leccionario para la fecha actual."""
    fecha_hoy = datetime.now().strftime("%Y-%m-%d")
    return obtener_lecturas(fecha_hoy)