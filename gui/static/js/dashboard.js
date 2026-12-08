/**
 * Dashboard & Interactive Charts Controller.
 * Light Editorial Palette: Verdigris (#0f766e), Cobalt (#1d4ed8),
 * Burnished Ochre (#b45309), Terracotta (#c2410c), Emerald (#15803d).
 */

document.addEventListener("DOMContentLoaded", function () {
  if (typeof Chart === "undefined") {
    console.log("Chart.js not loaded or offline; publication PNGs will serve as visuals.");
    return;
  }

  Chart.defaults.color = "#52525b";
  Chart.defaults.font.family = "'Plus Jakarta Sans', -apple-system, sans-serif";
  Chart.defaults.plugins.tooltip.backgroundColor = "#141918";
  Chart.defaults.plugins.tooltip.titleColor = "#faf8f4";
  Chart.defaults.plugins.tooltip.bodyColor = "#e4e4e7";
  Chart.defaults.plugins.tooltip.borderColor = "rgba(15, 118, 110, 0.35)";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;

  const overviewCanvas = document.getElementById("chart-overview-macro-f1");
  if (overviewCanvas) initOverviewMacroF1Chart(overviewCanvas);

  const compCanvas = document.getElementById("chart-comparison");
  if (compCanvas) initComparisonChart(compCanvas);

  const degCanvas = document.getElementById("chart-degradation");
  if (degCanvas) initDegradationChart(degCanvas);

  const radarCanvas = document.getElementById("chart-radar");
  if (radarCanvas) initRadarChart(radarCanvas);
});

function initOverviewMacroF1Chart(canvas) {
  fetch("/api/comparison")
    .then(res => res.json())
    .then(data => {
      const labels = [
        "LIAR R0 (Random)",
        "LIAR R1 (Source)",
        "PHEME R0 (Random)",
        "PHEME R2 (Event)",
        "PHEME R3 (Temporal)"
      ];

      const liarR0 = data.liar_table?.[0]?.macro_f1 ?? 0;
      const liarR1 = data.liar_table?.[1]?.macro_f1 ?? 0;
      const phemeR0 = data.pheme_table?.[0]?.macro_f1 ?? 0;
      const phemeR2 = data.pheme_table?.[1]?.macro_f1 ?? 0;
      const phemeR3 = data.pheme_table?.[2]?.macro_f1 ?? 0;

      new Chart(canvas, {
        type: "bar",
        data: {
          labels: labels,
          datasets: [{
            label: "Macro-F1 Score",
            data: [liarR0, liarR1, phemeR0, phemeR2, phemeR3],
            backgroundColor: [
              "rgba(15, 118, 110, 0.88)",
              "rgba(29, 78, 216, 0.85)",
              "rgba(21, 128, 61, 0.88)",
              "rgba(180, 83, 9, 0.85)",
              "rgba(194, 65, 12, 0.88)"
            ],
            borderColor: ["#0f766e", "#1d4ed8", "#15803d", "#b45309", "#c2410c"],
            borderWidth: 1,
            borderRadius: 5,
            barPercentage: 0.58,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: {
              beginAtZero: true,
              max: 1.0,
              grid: { color: "#ece9e1" },
              title: { display: true, text: "Macro-F1 Score", color: "#52525b" }
            },
            x: { grid: { display: false } }
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: ctx => `Macro-F1: ${ctx.parsed.y.toFixed(4)}`
              }
            }
          }
        }
      });
    });
}

function initComparisonChart(canvas) {
  fetch("/api/comparison")
    .then(res => res.json())
    .then(data => {
      const labels = [
        "LIAR R0: Random",
        "LIAR R1: Source",
        "PHEME R0: Random",
        "PHEME R2: Event",
        "PHEME R3: Temporal"
      ];

      const rows = [
        data.liar_table?.[0] || {},
        data.liar_table?.[1] || {},
        data.pheme_table?.[0] || {},
        data.pheme_table?.[1] || {},
        data.pheme_table?.[2] || {}
      ];

      new Chart(canvas, {
        type: "bar",
        data: {
          labels: labels,
          datasets: [
            {
              label: "Macro-F1 (Primary)",
              data: rows.map(r => r.macro_f1 ?? 0),
              backgroundColor: "rgba(15, 118, 110, 0.88)",
              borderColor: "#0f766e",
              borderWidth: 1,
              borderRadius: 4,
            },
            {
              label: "Accuracy",
              data: rows.map(r => r.accuracy ?? 0),
              backgroundColor: "rgba(29, 78, 216, 0.82)",
              borderColor: "#1d4ed8",
              borderWidth: 1,
              borderRadius: 4,
            },
            {
              label: "False Positive Rate (FPR)",
              data: rows.map(r => r.fpr ?? 0),
              backgroundColor: "rgba(194, 65, 12, 0.80)",
              borderColor: "#c2410c",
              borderWidth: 1,
              borderRadius: 4,
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, max: 1.0, grid: { color: "#ece9e1" } },
            x: { grid: { display: false } }
          },
          plugins: {
            legend: { position: "top", labels: { color: "#18181b", boxWidth: 12 } }
          }
        }
      });
    });
}

function initDegradationChart(canvas) {
  fetch("/api/comparison")
    .then(res => res.json())
    .then(data => {
      const pd = data.pheme_degradation;
      if (!pd) return;

      new Chart(canvas, {
        type: "line",
        data: {
          labels: [
            "PHEME R0: Random IID",
            "PHEME R2: Event-Disjoint",
            "PHEME R3: Temporal Drift"
          ],
          datasets: [{
            label: "Macro-F1 Score",
            data: [pd.r0_iid_f1, pd.r2_event_f1, pd.r3_temporal_f1],
            borderColor: "#c2410c",
            backgroundColor: "rgba(194, 65, 12, 0.10)",
            pointBackgroundColor: ["#15803d", "#b45309", "#c2410c"],
            pointBorderColor: "#ffffff",
            pointBorderWidth: 2,
            pointRadius: 7,
            pointHoverRadius: 9,
            fill: true,
            tension: 0.25,
            borderWidth: 2.5,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: {
              beginAtZero: true,
              max: 1.0,
              grid: { color: "#ece9e1" },
              title: { display: true, text: "Macro-F1 Score", color: "#52525b" }
            },
            x: { grid: { color: "#f3f1ea" } }
          },
          plugins: { legend: { display: false } }
        }
      });
    });
}

function initRadarChart(canvas) {
  fetch("/api/comparison")
    .then(res => res.json())
    .then(data => {
      const rows = data.comparison_table || [];
      const findExp = id => rows.find(r => r.exp_id === id) || {};
      const r0 = findExp("r0");
      const r1 = findExp("r1");
      const r2 = findExp("r2");
      const r3 = findExp("r3");

      const toVec = r => [
        r.macro_f1 ?? 0,
        r.accuracy ?? 0,
        r.precision ?? 0,
        r.recall ?? 0,
        1 - (r.fpr ?? 0)
      ];

      new Chart(canvas, {
        type: "radar",
        data: {
          labels: ["Macro-F1", "Accuracy", "Precision", "Recall", "Specificity (1-FPR)"],
          datasets: [
            {
              label: "R0 (LIAR Random)",
              data: toVec(r0),
              borderColor: "#0f766e",
              backgroundColor: "rgba(15, 118, 110, 0.12)",
              borderWidth: 2,
            },
            {
              label: "R1 (LIAR Source)",
              data: toVec(r1),
              borderColor: "#1d4ed8",
              backgroundColor: "rgba(29, 78, 216, 0.10)",
              borderWidth: 2,
            },
            {
              label: "R2 (PHEME Event)",
              data: toVec(r2),
              borderColor: "#b45309",
              backgroundColor: "rgba(180, 83, 9, 0.10)",
              borderWidth: 2,
            },
            {
              label: "R3 (PHEME Temporal)",
              data: toVec(r3),
              borderColor: "#c2410c",
              backgroundColor: "rgba(194, 65, 12, 0.12)",
              borderWidth: 2,
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            r: {
              min: 0,
              max: 1.0,
              ticks: { stepSize: 0.25, backdropColor: "transparent", color: "#71717a" },
              grid: { color: "#e3dfd5" },
              angleLines: { color: "#e3dfd5" },
              pointLabels: { color: "#18181b", font: { size: 11, weight: "600" } }
            }
          },
          plugins: {
            legend: { position: "bottom", labels: { color: "#18181b", boxWidth: 12, padding: 14 } }
          }
        }
      });
    });
}
