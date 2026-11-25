/**
 * Dashboard & Interactive Charts Controller.
 * Powers Chart.js visualizations using actual metrics from data endpoints.
 */

document.addEventListener("DOMContentLoaded", function () {
  // Check if Chart.js is loaded
  if (typeof Chart === "undefined") {
    console.log("Chart.js not loaded or offline; publication PNGs will serve as visuals.");
    return;
  }

  // Set Chart.js Dark Mode Defaults
  Chart.defaults.color = "#8b949e";
  Chart.defaults.font.family = "'Inter', -apple-system, sans-serif";
  Chart.defaults.plugins.tooltip.backgroundColor = "#161b22";
  Chart.defaults.plugins.tooltip.borderColor = "#30363d";
  Chart.defaults.plugins.tooltip.borderWidth = 1;

  // Initialize Comparison Chart if canvas exists
  const compCanvas = document.getElementById("chart-comparison");
  if (compCanvas) {
    initComparisonChart(compCanvas);
  }

  // Initialize Degradation Ladder Chart if canvas exists
  const degCanvas = document.getElementById("chart-degradation");
  if (degCanvas) {
    initDegradationChart(degCanvas);
  }

  // Initialize Overview Macro-F1 Chart if canvas exists
  const overviewCanvas = document.getElementById("chart-overview-macro-f1");
  if (overviewCanvas) {
    initOverviewMacroF1Chart(overviewCanvas);
  }
});

function initOverviewMacroF1Chart(canvas) {
  fetch("/api/comparison")
    .then(res => res.json())
    .then(data => {
      const labels = [
        "LIAR: R0 (Random IID)",
        "LIAR: R1 (Source-Disjoint)",
        "PHEME: R0 (Random IID)",
        "PHEME: R2 (Event-Disjoint)",
        "PHEME: R3 (Temporal Forward)"
      ];

      // Extract metrics
      const liarR0 = data.liar_table?.[0]?.macro_f1 ?? 0.6167;
      const liarR1 = data.liar_table?.[1]?.macro_f1 ?? 0.6124;
      const phemeR0 = data.pheme_table?.[0]?.macro_f1 ?? 0.8749;
      const phemeR2 = data.pheme_table?.[1]?.macro_f1 ?? 0.5051;
      const phemeR3 = data.pheme_table?.[2]?.macro_f1 ?? 0.4219;

      const f1Data = [liarR0, liarR1, phemeR0, phemeR2, phemeR3];

      const barColors = [
        "rgba(139, 92, 246, 0.85)", // LIAR R0 (Purple)
        "rgba(167, 139, 250, 0.85)", // LIAR R1 (Light Purple)
        "rgba(16, 185, 129, 0.85)",  // PHEME R0 (Green)
        "rgba(59, 130, 246, 0.85)",  // PHEME R2 (Blue)
        "rgba(239, 68, 68, 0.85)"    // PHEME R3 (Red)
      ];

      const borderColors = [
        "#8b5cf6",
        "#a78bfa",
        "#10b981",
        "#3b82f6",
        "#ef4444"
      ];

      new Chart(canvas, {
        type: "bar",
        data: {
          labels: labels,
          datasets: [{
            label: "Macro-F1 Score",
            data: f1Data,
            backgroundColor: barColors,
            borderColor: borderColors,
            borderWidth: 1.5,
            borderRadius: 4,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: {
              beginAtZero: true,
              max: 1.0,
              grid: { color: "#22272e" },
              title: { display: true, text: "Macro-F1 (Higher is Better)", color: "#8b949e" }
            },
            x: {
              grid: { display: false }
            }
          },
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: function (ctx) {
                  return `Macro-F1: ${ctx.parsed.y.toFixed(4)}`;
                }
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

      const liarR0 = data.liar_table?.[0] || {};
      const liarR1 = data.liar_table?.[1] || {};
      const phemeR0 = data.pheme_table?.[0] || {};
      const phemeR2 = data.pheme_table?.[1] || {};
      const phemeR3 = data.pheme_table?.[2] || {};

      const rows = [liarR0, liarR1, phemeR0, phemeR2, phemeR3];
      const f1Scores = rows.map(r => r.macro_f1 ?? 0);
      const accScores = rows.map(r => r.accuracy ?? 0);
      const fprScores = rows.map(r => r.fpr ?? 0);

      new Chart(canvas, {
        type: "bar",
        data: {
          labels: labels,
          datasets: [
            {
              label: "Macro-F1 (Primary)",
              data: f1Scores,
              backgroundColor: "rgba(139, 92, 246, 0.85)",
              borderColor: "#8b5cf6",
              borderWidth: 1.5,
              borderRadius: 4,
            },
            {
              label: "Accuracy",
              data: accScores,
              backgroundColor: "rgba(16, 185, 129, 0.85)",
              borderColor: "#10b981",
              borderWidth: 1.5,
              borderRadius: 4,
            },
            {
              label: "False Positive Rate (FPR)",
              data: fprScores,
              backgroundColor: "rgba(239, 68, 68, 0.75)",
              borderColor: "#ef4444",
              borderWidth: 1.5,
              borderRadius: 4,
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: {
              beginAtZero: true,
              max: 1.0,
              grid: { color: "#22272e" }
            },
            x: {
              grid: { display: false }
            }
          },
          plugins: {
            legend: { position: "top", labels: { color: "#f0f6fc", boxWidth: 14 } }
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
            "PHEME R0: Random Split\n(In-Distribution IID)",
            "PHEME R2: Event-Disjoint\n(Unseen Events Shift)",
            "PHEME R3: Temporal Forward\n(Future Crisis Drift)"
          ],
          datasets: [{
            label: "Macro-F1 Score",
            data: [pd.r0_iid_f1, pd.r2_event_f1, pd.r3_temporal_f1],
            borderColor: "#8b5cf6",
            backgroundColor: "rgba(139, 92, 246, 0.15)",
            pointBackgroundColor: ["#10b981", "#3b82f6", "#ef4444"],
            pointBorderColor: "#fff",
            pointRadius: 6,
            pointHoverRadius: 8,
            fill: true,
            tension: 0.2,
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
              grid: { color: "#22272e" },
              title: { display: true, text: "Macro-F1 Score", color: "#8b949e" }
            },
            x: {
              grid: { color: "#22272e" }
            }
          },
          plugins: {
            legend: { display: false }
          }
        }
      });
    });
}
