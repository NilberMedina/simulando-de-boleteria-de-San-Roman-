from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N = 1000
SEED = 230
LOW, MODE, HIGH = 1.0, 3.0, 8.0  # minutos, supuesto provisional
ARRIVAL_RATE = 0.5  # llegadas por minuto; supuesto provisional para hora punta


def triangular_inverse(u: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    """Transformación inversa para Triangular(low, mode, high)."""
    split = (mode - low) / (high - low)
    left = low + np.sqrt(u * (high - low) * (mode - low))
    right = high - np.sqrt((1.0 - u) * (high - low) * (high - mode))
    return np.where(u < split, left, right)


def triangular_cdf(x: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    split = (mode - low) / (high - low)
    left = (x - low) ** 2 / ((high - low) * (mode - low))
    right = 1.0 - (high - x) ** 2 / ((high - low) * (high - mode))
    return np.where(x <= low, 0.0, np.where(x < mode, left, np.where(x < high, right, 1.0)))


def triangular_pdf(x: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    left = 2.0 * (x - low) / ((high - low) * (mode - low))
    right = 2.0 * (high - x) / ((high - low) * (high - mode))
    return np.where(x < low, 0.0, np.where(x <= mode, left, np.where(x < high, right, 0.0)))


def rejection_sample(rng: np.random.Generator, n: int) -> tuple[np.ndarray, int]:
    """Muestreo por aceptación-rechazo usando Uniforme(low, high) como propuesta."""
    accepted: list[float] = []
    proposed = 0
    max_density = 2.0 / (HIGH - LOW)
    while len(accepted) < n:
        x = rng.uniform(LOW, HIGH)
        y = rng.random()
        proposed += 1
        if y <= float(triangular_pdf(np.array([x]), LOW, MODE, HIGH)[0] / max_density):
            accepted.append(x)
    return np.asarray(accepted), proposed


def composition_sample(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mezcla ilustrativa: trámite sencillo frente a trámite complejo.

    Pesos y parámetros provisionales; reemplazar por observaciones si existen.
    """
    complex_case = rng.random(n) < 0.30
    values = np.empty(n)
    simple_n = int((~complex_case).sum())
    complex_n = int(complex_case.sum())
    values[~complex_case] = triangular_inverse(rng.random(simple_n), 1.0, 2.0, 5.0)
    values[complex_case] = triangular_inverse(rng.random(complex_n), 4.0, 7.0, 12.0)
    return values, complex_case


def chi_square_equal_probability_bins(values: np.ndarray, bins: int = 8) -> tuple[float, list[int]]:
    # Los límites se calculan con F^-1 para que la hipótesis teórica espere n/bins.
    probs = np.linspace(0.0, 1.0, bins + 1)
    edges = triangular_inverse(np.clip(probs, 1e-12, 1.0 - 1e-12), LOW, MODE, HIGH)
    edges[0], edges[-1] = -np.inf, np.inf
    observed, _ = np.histogram(values, bins=edges)
    expected = len(values) / bins
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    return statistic, observed.astype(int).tolist()


def ks_statistic(values: np.ndarray) -> float:
    sorted_values = np.sort(values)
    f = triangular_cdf(sorted_values, LOW, MODE, HIGH)
    n = len(values)
    upper = np.max(np.arange(1, n + 1) / n - f)
    lower = np.max(f - np.arange(0, n) / n)
    return float(max(upper, lower))


def write_csv(path: Path, header: list[str], rows: list[tuple]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_histogram_svg(path: Path, groups: list[tuple[str, np.ndarray, str]], title: str) -> None:
    width, height = 800, 450
    left, right, top, bottom = 65, 25, 45, 55
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = 0.0, 13.0
    bin_edges = np.linspace(x_min, x_max, 27)
    max_density = 0.65
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="25" text-anchor="middle" font-family="Arial" font-size="18">{title}</text>']
    colors = ["#3572A5", "#D97706", "#2E8B57"]
    for gi, (name, data, _color) in enumerate(groups):
        counts, _ = np.histogram(data, bins=bin_edges, density=True)
        bar_width = plot_w / (len(bin_edges) - 1)
        opacity = 0.42 if len(groups) > 1 else 0.65
        for i, density in enumerate(counts):
            x = left + i * bar_width
            y = top + plot_h - min(float(density), max_density) / max_density * plot_h
            h = top + plot_h - y
            out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{h:.2f}" fill="{colors[gi]}" fill-opacity="{opacity}"/>')
    # Superpone a cada histograma su propia densidad teórica.
    xs = np.linspace(x_min, x_max, 300)
    for gi, (name, _, _color) in enumerate(groups):
        if name == "Composición":
            pdf_values = (
                0.70 * triangular_pdf(xs, 1.0, 2.0, 5.0)
                + 0.30 * triangular_pdf(xs, 4.0, 7.0, 12.0)
            )
        else:
            pdf_values = triangular_pdf(xs, LOW, MODE, HIGH)
        pts = []
        for x, density in zip(xs, pdf_values):
            px = left + (x - x_min) / (x_max - x_min) * plot_w
            py = top + plot_h - min(float(density), max_density) / max_density * plot_h
            pts.append(f'{px:.1f},{py:.1f}')
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colors[gi]}" stroke-width="2.5"/>')
    out += [f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>']
    for tick in range(0, 14, 2):
        x = left + tick / (x_max - x_min) * plot_w
        out.append(f'<text x="{x:.1f}" y="{top+plot_h+24}" text-anchor="middle" font-family="Arial" font-size="12">{tick}</text>')
    out.append(f'<text x="{left+plot_w/2}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="13">Tiempo de atención (minutos)</text>')
    legend_y = top + 18
    for i, (name, _, _) in enumerate(groups):
        out.append(f'<rect x="{left+10}" y="{legend_y+i*20}" width="13" height="13" fill="{colors[i]}" fill-opacity="0.65"/>')
        out.append(f'<text x="{left+30}" y="{legend_y+11+i*20}" font-family="Arial" font-size="12">{name}</text>')
    out.append(f'<text x="{left+230}" y="{legend_y+11}" font-family="Arial" font-size="12">Cada curva coincide con el color de su muestra</text>')
    out.append('</svg>')
    path.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    rng = np.random.default_rng(SEED)
    inverse = triangular_inverse(rng.random(N), LOW, MODE, HIGH)
    rejection_rng = np.random.default_rng(SEED + 1)
    rejection, proposed = rejection_sample(rejection_rng, N)
    composition_rng = np.random.default_rng(SEED + 2)
    mixed, complex_case = composition_sample(composition_rng, N)
    arrival_rng = np.random.default_rng(SEED + 3)
    interarrival = arrival_rng.exponential(1.0 / ARRIVAL_RATE, N)

    write_csv(HERE / "muestras.csv", ["id", "entre_llegadas_min", "transformacion_inversa_min", "aceptacion_rechazo_min", "composicion_min", "tipo_operacion"],
              [(i + 1, f"{interarrival[i]:.6f}", f"{inverse[i]:.6f}", f"{rejection[i]:.6f}", f"{mixed[i]:.6f}", "compleja" if complex_case[i] else "sencilla") for i in range(N)])
    write_histogram_svg(HERE / "histogramas.svg", [
        ("Transformación inversa", inverse, "#3572A5"),
        ("Aceptación-rechazo", rejection, "#D97706"),
        ("Composición", mixed, "#2E8B57"),
    ], "Tiempos simulados de atención en boletería")

    chi, observed = chi_square_equal_probability_bins(inverse)
    ks = ks_statistic(inverse)
    ks_critical = 1.36 / math.sqrt(N)
    accept_rate = N / proposed
    summary = [
        "RESULTADOS DE EJEMPLO; NO SON REGISTROS DE SAN ROMÁN",
        f"n={N}; semilla={SEED}; Triangular({LOW}, {MODE}, {HIGH}) minutos",
        f"Llegadas auxiliares: Exponencial(lambda={ARRIVAL_RATE}/min); media={1.0/ARRIVAL_RATE:.1f} min (supuesto)",
        f"Aceptación-rechazo: propuestas={proposed}; aceptados={N}; tasa={accept_rate:.4f}",
        f"Chi-cuadrado: clases=8; observadas={observed}; esperada por clase={N/8:.1f}; estadístico={chi:.4f}; crítico df=7, alfa=.05: 14.067",
        f"Kolmogórov-Smirnov: D={ks:.4f}; crítico aproximado alfa=.05: {ks_critical:.4f}",
        f"Mezcla: complejas={int(complex_case.sum())} ({complex_case.mean():.1%}); sencillas={int((~complex_case).sum())} ({(~complex_case).mean():.1%})",
    ]
    (HERE / "resultados.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
