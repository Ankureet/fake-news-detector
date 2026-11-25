/**
 * Experiment Runner Client-Side Controller.
 * Handles triggering background subprocess runs and live streaming stdout logs.
 */

let activePollInterval = null;
let currentRunningExp = null;

function triggerExperimentRun(expId) {
  const btn = document.getElementById(`run-btn-${expId}`);
  if (btn) btn.disabled = true;

  // Show modal
  const modal = document.getElementById("runner-modal");
  const modalTitle = document.getElementById("modal-exp-title");
  const modalConsole = document.getElementById("modal-console");
  const modalStatus = document.getElementById("modal-status-badge");

  if (modalTitle) modalTitle.innerText = `Executing ${expId.toUpperCase()} Baseline`;
  if (modalConsole) modalConsole.innerText = `[CLIENT] Initializing execution request for ${expId.toUpperCase()}...\n`;
  if (modalStatus) {
    modalStatus.className = "exp-badge badge-warning";
    modalStatus.innerText = "STARTING";
  }
  if (modal) modal.classList.add("active");

  currentRunningExp = expId;

  fetch(`/api/experiments/run/${expId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" }
  })
  .then(res => res.json())
  .then(data => {
    if (!data.success) {
      if (modalConsole) modalConsole.innerText += `\n[ERROR]: ${data.message}\n`;
      if (modalStatus) {
        modalStatus.className = "exp-badge badge-warning";
        modalStatus.innerText = "BUSY / REJECTED";
      }
      return;
    }

    if (modalConsole) modalConsole.innerText += `[CLIENT]: ${data.message}\nConnecting live log stream...\n`;
    startLogPolling(expId);
  })
  .catch(err => {
    if (modalConsole) modalConsole.innerText += `\n[NETWORK ERROR]: ${err.message}\n`;
    if (modalStatus) {
      modalStatus.className = "exp-badge badge-warning";
      modalStatus.innerText = "FAILED";
    }
  });
}

function startLogPolling(expId) {
  if (activePollInterval) clearInterval(activePollInterval);

  activePollInterval = setInterval(() => {
    fetch(`/api/experiments/status/${expId}`)
      .then(res => res.json())
      .then(statusData => {
        const modalConsole = document.getElementById("modal-console");
        const modalStatus = document.getElementById("modal-status-badge");

        if (statusData.log_preview && modalConsole) {
          modalConsole.innerText = statusData.log_preview;
          modalConsole.scrollTop = modalConsole.scrollHeight;
        }

        if (statusData.status === "RUNNING") {
          if (modalStatus) {
            modalStatus.className = "exp-badge badge-purple";
            modalStatus.innerText = "RUNNING";
          }
        } else if (statusData.status === "COMPLETED") {
          clearInterval(activePollInterval);
          activePollInterval = null;
          if (modalStatus) {
            modalStatus.className = "exp-badge badge-success";
            modalStatus.innerText = "COMPLETED";
          }
          const closeBtn = document.getElementById("modal-close-btn");
          if (closeBtn) closeBtn.innerText = "Done (Reloading...)";
          setTimeout(() => {
            window.location.reload();
          }, 1800);
        } else if (statusData.status === "FAILED") {
          clearInterval(activePollInterval);
          activePollInterval = null;
          if (modalStatus) {
            modalStatus.className = "exp-badge badge-warning";
            modalStatus.innerText = "FAILED";
          }
          const btn = document.getElementById(`run-btn-${expId}`);
          if (btn) btn.disabled = false;
        }
      })
      .catch(err => {
        console.error("Polling error:", err);
      });
  }, 1200);
}

function closeRunnerModal() {
  const modal = document.getElementById("runner-modal");
  if (modal) modal.classList.remove("active");
  if (activePollInterval) {
    clearInterval(activePollInterval);
    activePollInterval = null;
  }
}
