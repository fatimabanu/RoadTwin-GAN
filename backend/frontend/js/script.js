/**
 * RoadTwin-GAN Master Client Script
 * Communicates with Flask Backend via REST APIs (/api/health, /api/upload)
 * Handles View Navigation (Landing vs Dashboard), Tabs, Before/After Slider, and State Sync
 */

// Configuration: Dynamic Flask backend URL (supports same-origin when served by Flask, or 127.0.0.1:5000 fallback)
const BACKEND_BASE_URL = window.location.protocol.startsWith('http')
  ? window.location.origin
  : 'http://127.0.0.1:5000';

// DOM Element References (All 22 Original IDs Preserved)
const serverStatusBadge = document.getElementById('serverStatusBadge');
const statusDot = document.getElementById('statusDot');
const statusLabel = document.getElementById('statusLabel');

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const dropZonePrompt = document.getElementById('dropZonePrompt');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const previewFilename = document.getElementById('previewFilename');
const previewFilesize = document.getElementById('previewFilesize');

const uploadBtn = document.getElementById('uploadBtn');
const resetBtn = document.getElementById('resetBtn');
const btnSpinner = document.getElementById('btnSpinner');

const feedbackAlert = document.getElementById('feedbackAlert');
const alertIcon = document.getElementById('alertIcon');
const alertMessage = document.getElementById('alertMessage');

const metadataSection = document.getElementById('metadataSection');
const metaWidth = document.getElementById('metaWidth');
const metaHeight = document.getElementById('metaHeight');
const metaChannels = document.getElementById('metaChannels');
const metaSize = document.getElementById('metaSize');

// Extended Elements for New Layout & Interactions
const landingView = document.getElementById('landingView');
const dashboardView = document.getElementById('dashboardView');
const sliderRange = document.getElementById('sliderRange');
const sliderLayerAfter = document.getElementById('sliderLayerAfter');
const sliderHandle = document.getElementById('sliderHandle');
const rawSliderImg = document.getElementById('rawSliderImg');
const detectionRawImg = document.getElementById('detectionRawImg');
const detailUploadTime = document.getElementById('detailUploadTime');
const detailFormat = document.getElementById('detailFormat');

// Application State
let selectedFile = null;
let currentTab = 'twin';

// ==========================================================================
// 1. Backend Health Check
// ==========================================================================

async function checkBackendHealth() {
  try {
    if (statusDot) statusDot.className = 'status-dot pulse';
    if (statusLabel) statusLabel.textContent = 'Connecting...';

    const response = await fetch(`${BACKEND_BASE_URL}/api/health`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' }
    });

    if (response.ok) {
      const data = await response.json();
      if (statusDot) statusDot.className = 'status-dot online';
      if (statusLabel) {
        statusLabel.textContent = `Backend Online (${data.service.split(' ')[0]})`;
        statusLabel.title = `Status: ${data.status} | AI: ${data.ai_status.gan_model}`;
      }
      // Sync secondary status badge on landing page if present
      const heroStatus = document.getElementById('heroStatusPill');
      if (heroStatus) {
        heroStatus.innerHTML = `<span class="status-dot online"></span><span>Backend Online (v0.1.0)</span>`;
      }
    } else {
      throw new Error(`Server returned status ${response.status}`);
    }
  } catch (error) {
    if (statusDot) statusDot.className = 'status-dot offline';
    if (statusLabel) {
      statusLabel.textContent = 'Backend Offline';
      statusLabel.title = `Cannot reach ${BACKEND_BASE_URL}. Ensure Flask app is running.`;
    }
    const heroStatus = document.getElementById('heroStatusPill');
    if (heroStatus) {
      heroStatus.innerHTML = `<span class="status-dot offline"></span><span>Backend Offline (Run python app.py)</span>`;
    }
    console.warn('Backend health check failed:', error.message);
  }
}

// ==========================================================================
// 2. File Selection & Drag-and-Drop Handlers
// ==========================================================================

if (browseBtn && fileInput) {
  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });
}

if (dropZone && fileInput) {
  dropZone.addEventListener('click', () => {
    if (!selectedFile) {
      fileInput.click();
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  });

  // Drag & drop event listeners with pulsing animation
  ['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove('dragover');
    });
  });

  dropZone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files[0]) {
      handleFileSelection(dt.files[0]);
    }
  });
}

function handleFileSelection(file) {
  const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
  
  if (!allowedTypes.includes(file.type)) {
    showAlert('error', '❌ Please select a valid road image (JPEG, PNG, or WebP).');
    return;
  }

  // Max 16 MB validation
  if (file.size > 16 * 1024 * 1024) {
    showAlert('error', '❌ File size exceeds 16 MB limit.');
    return;
  }

  selectedFile = file;

  // Render Image Preview & propagate to all tab viewports
  const reader = new FileReader();
  reader.onload = (e) => {
    const imgSrc = e.target.result;
    
    // Main preview in upload card
    if (imagePreview) imagePreview.src = imgSrc;
    if (previewFilename) previewFilename.textContent = file.name;
    if (previewFilesize) previewFilesize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
    
    if (dropZonePrompt) dropZonePrompt.style.display = 'none';
    if (previewContainer) previewContainer.style.display = 'block';
    if (uploadBtn) uploadBtn.disabled = false;
    hideAlert();

    // Propagate image to Before/After Slider
    if (rawSliderImg) {
      rawSliderImg.src = imgSrc;
      rawSliderImg.style.display = 'block';
      const emptyRaw = document.getElementById('emptyRawPlaceholder');
      if (emptyRaw) emptyRaw.style.display = 'none';
    }

    // Propagate image to Defect Detection Viewer
    if (detectionRawImg) {
      detectionRawImg.src = imgSrc;
      detectionRawImg.style.display = 'block';
      const emptyDet = document.getElementById('emptyDetPlaceholder');
      if (emptyDet) emptyDet.style.display = 'none';
    }

    // Update details tab file name and format
    const detName = document.getElementById('detailFilename');
    if (detName) detName.textContent = file.name;
    if (detailFormat) detailFormat.textContent = file.type.split('/')[1].toUpperCase();
    if (detailUploadTime) detailUploadTime.textContent = new Date().toLocaleTimeString();
  };
  reader.readAsDataURL(file);
}

// ==========================================================================
// 3. Image Upload & OpenCV Validation Request
// ==========================================================================

if (uploadBtn) {
  uploadBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    setLoadingState(true);
    hideAlert();

    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
      const response = await fetch(`${BACKEND_BASE_URL}/api/upload`, {
        method: 'POST',
        body: formData
      });

      const data = await response.json();

      if (response.ok && data.status === 'success') {
        const pred = data.prediction || {};
        const boxes = pred.bounding_boxes || [];
        const dmgType = (pred.damage_type || 'normal').toLowerCase();
        const confPct = ((pred.confidence || 0) * 100).toFixed(1);
        const severity = pred.severity || 'None';

        window.lastDetectedDamageType = dmgType;
        window.lastBoundingBoxes = boxes;
        window.lastPrediction = pred;
        window.twinModeIndex = 0; // Reset variation cycle to structural

        showAlert(
          'success',
          `✅ AI Inspection Complete! Surface classified as ${dmgType.toUpperCase()} (${confPct}%) with ${severity} severity.`
        );

        // Display OpenCV image metadata
        if (metaWidth) metaWidth.textContent = `${data.file_info.width_px} px`;
        if (metaHeight) metaHeight.textContent = `${data.file_info.height_px} px`;
        if (metaChannels) metaChannels.textContent = `${data.file_info.channels}`;
        if (metaSize) metaSize.textContent = `${data.file_info.size_kb} KB`;
        if (metadataSection) metadataSection.style.display = 'block';

        // 1. Render crisp Pixel-Aligned Digital Twin directly from upload response
        const applyDigitalTwin = (twinObj) => {
          if (!twinObj || !twinObj.image_base64) return;
          const ganSliderImg = document.getElementById('ganSliderImg');
          const twinPlaceholder = document.getElementById('twinPlaceholder');
          const twinBanner = document.getElementById('twinWarningBanner');
          const twinTitle = document.getElementById('twinWarningTitle');
          const twinText = document.getElementById('twinWarningText');
          const twinIcon = document.getElementById('twinWarningIcon');
          const twinTagLabel = document.getElementById('twinTagLabel');

          if (ganSliderImg) {
            ganSliderImg.src = twinObj.image_base64;
            ganSliderImg.style.display = 'block';
          }
          if (twinPlaceholder) twinPlaceholder.style.display = 'none';
          if (twinTagLabel) twinTagLabel.textContent = twinObj.mode_label || 'Synthetic GAN Twin';

          if (twinBanner) {
            twinBanner.style.borderColor = '#10B981';
            twinBanner.style.background = 'rgba(16, 185, 129, 0.08)';
          }
          if (twinIcon) twinIcon.textContent = '✨';
          if (twinTitle) {
            twinTitle.textContent = `${twinObj.mode_label || 'Digital Twin Active'}: ${dmgType.toUpperCase()}`;
            twinTitle.style.color = '#059669';
          }
          if (twinText) {
            twinText.textContent = `Pixel-aligned Digital Twin synthesized at ${twinObj.width}x${twinObj.height}px. Drag slider to compare ground truth vs GAN output.`;
          }
        };

        if (data.digital_twin) {
          applyDigitalTwin(data.digital_twin);
        }

        // 2. Populate Defect Detection tab with accurate YOLO + OpenCV overlay
        updateDetectionOverlay();

        const potholeCount = pred.pothole_count !== undefined
          ? pred.pothole_count
          : boxes.filter(b => (b.label || '').toLowerCase() === 'pothole').length;
        const crackCount = pred.crack_count !== undefined
          ? pred.crack_count
          : boxes.filter(b => (b.label || '').toLowerCase() === 'crack').length;
        const totalDefects = pred.total_defects !== undefined ? pred.total_defects : boxes.length;

        const statPotholes = document.getElementById('statPotholes');
        const statCracks = document.getElementById('statCracks');
        const statTotal = document.getElementById('statTotalDefects');
        const badgePotholes = document.getElementById('badgePotholes');
        const badgeCracks = document.getElementById('badgeCracks');
        const badgeTotal = document.getElementById('badgeTotalDefects');
        const subPotholes = document.getElementById('subPotholes');
        const subCracks = document.getElementById('subCracks');
        const subTotal = document.getElementById('subTotalDefects');
        const labelConfidence = document.getElementById('labelConfidence');

        if (labelConfidence) labelConfidence.textContent = `${confPct}%`;

        if (statPotholes) statPotholes.textContent = String(potholeCount);
        if (statCracks) statCracks.textContent = String(crackCount);
        if (statTotal) statTotal.textContent = String(totalDefects);

        if (potholeCount > 0) {
          if (badgePotholes) { badgePotholes.textContent = `${severity} Hazard`; badgePotholes.className = 'badge-online'; }
          if (subPotholes) subPotholes.textContent = `${potholeCount} localized pothole cavity region${potholeCount > 1 ? 's' : ''}`;
        } else {
          if (badgePotholes) { badgePotholes.textContent = 'None'; badgePotholes.className = 'badge-pending'; }
          if (subPotholes) subPotholes.textContent = 'No pothole cavities detected';
        }

        if (crackCount > 0) {
          if (badgeCracks) { badgeCracks.textContent = `${severity} Distress`; badgeCracks.className = 'badge-online'; }
          if (subCracks) subCracks.textContent = `${crackCount} structural crack region${crackCount > 1 ? 's' : ''}`;
        } else {
          if (badgeCracks) { badgeCracks.textContent = 'None'; badgeCracks.className = 'badge-pending'; }
          if (subCracks) subCracks.textContent = 'No structural pavement cracks detected';
        }

        if (totalDefects > 0) {
          if (badgeTotal) { badgeTotal.textContent = `${totalDefects} Distress`; badgeTotal.className = 'badge-online'; }
          if (subTotal) subTotal.textContent = `${pred.affected_area_pct || 0}% surface area affected`;
        } else {
          if (badgeTotal) { badgeTotal.textContent = '0 Distress'; badgeTotal.className = 'badge-pending'; }
          if (subTotal) subTotal.textContent = 'Road surface intact (normal)';
        }

        // 3. Populate Defect Table with real coordinates & per-box confidence
        const defectTableBody = document.getElementById('defectTableBody');
        if (defectTableBody) {
          if (boxes.length > 0) {
            defectTableBody.innerHTML = boxes.map(b => {
              const boxConf = b.confidence !== undefined ? `${(Number(b.confidence) * 100).toFixed(1)}%` : `${confPct}%`;
              const boxSev = (b.confidence >= 0.65 || (b.area_pct || 0) >= 6.0) ? 'High' : severity;
              return `
              <tr>
                <td class="font-mono">#DEF-${b.id}</td>
                <td><strong style="text-transform:capitalize;">${b.label || dmgType}</strong></td>
                <td class="font-mono">${boxConf}</td>
                <td class="font-mono">[x:${b.x}, y:${b.y}, w:${b.width}, h:${b.height}]</td>
                <td><span class="badge-online" style="background:${boxSev === 'High' ? '#DC2626' : '#D97706'}; color:white; font-size:0.75rem; padding:2px 8px; border-radius:4px;">${boxSev}</span></td>
              </tr>
            `;
            }).join('');
          } else {
            defectTableBody.innerHTML = `
              <tr>
                <td colspan="5" style="text-align:center; padding:1.25rem; color:#059669; font-weight:600;">
                  ✅ No structural pavement anomalies detected. Road surface is normal/intact.
                </td>
              </tr>
            `;
          }
        }

        // 4. Populate Image Details Tab (Tab 4) with Model & Civic Intelligence
        const detailDamageClass = document.getElementById('detailDamageClass');
        const detailConfidence = document.getElementById('detailConfidence');
        const detailSurfaceMetrics = document.getElementById('detailSurfaceMetrics');
        const detailRecommendation = document.getElementById('detailRecommendation');

        if (detailDamageClass) {
          detailDamageClass.textContent = `${dmgType.toUpperCase()} (${severity} Distress)`;
        }
        if (detailConfidence) {
          detailConfidence.textContent = `${confPct}% (YOLO11 + RoadDamageCNN Ensemble)`;
        }
        if (detailSurfaceMetrics) {
          const feats = pred.surface_features || {};
          const sharp = feats.sharpness !== undefined ? Number(feats.sharpness).toFixed(1) : '--';
          const contrast = feats.contrast !== undefined ? Number(feats.contrast).toFixed(1) : '--';
          detailSurfaceMetrics.textContent = `Sharpness Score: ${sharp} | Contrast: ${contrast}`;
        }
        if (detailRecommendation && pred.recommendation) {
          detailRecommendation.textContent = pred.recommendation;
          detailRecommendation.style.color = severity === 'High' ? '#DC2626' : (severity === 'Moderate' ? '#D97706' : '#059669');
        }

        // 5. Update complete workflow stepper active state (Steps 1 - 5)
        for (let s = 1; s <= 5; s++) {
          const stepEl = document.getElementById(`workflowStep${s}`);
          if (stepEl) stepEl.classList.add('active');
        }

        console.info('Backend Response:', data);
      } else {
        showAlert('error', `❌ Upload Failed: ${data.message || 'Unknown error occurred.'}`);
      }
    } catch (error) {
      showAlert(
        'error',
        `❌ Connection Error: Unable to reach Flask backend at ${BACKEND_BASE_URL}. Ensure 'python app.py' is running.`
      );
      console.error('Upload Error:', error);
    } finally {
      setLoadingState(false);
    }
  });
}

// ==========================================================================
// 4. Reset & Helper Utilities
// ==========================================================================

if (resetBtn) {
  resetBtn.addEventListener('click', resetAll);
}

function resetAll() {
  selectedFile = null;
  window.lastPrediction = null;
  window.lastBoundingBoxes = [];
  if (fileInput) fileInput.value = '';
  if (imagePreview) imagePreview.src = '';
  if (dropZonePrompt) dropZonePrompt.style.display = 'block';
  if (previewContainer) previewContainer.style.display = 'none';
  if (uploadBtn) uploadBtn.disabled = true;
  if (metadataSection) metadataSection.style.display = 'none';
  if (sliderComparisonBox) sliderComparisonBox.style.setProperty('--split', '50%');
  if (sliderRange) sliderRange.value = '50';
  hideAlert();

  // Reset slider views
  if (rawSliderImg) {
    rawSliderImg.src = '';
    rawSliderImg.style.display = 'none';
    const emptyRaw = document.getElementById('emptyRawPlaceholder');
    if (emptyRaw) emptyRaw.style.display = 'flex';
  }

  const ganSliderImg = document.getElementById('ganSliderImg');
  const twinPlaceholder = document.getElementById('twinPlaceholder');
  if (ganSliderImg) {
    ganSliderImg.src = '';
    ganSliderImg.style.display = 'none';
  }
  if (twinPlaceholder) twinPlaceholder.style.display = 'flex';

  const twinBanner = document.getElementById('twinWarningBanner');
  const twinTitle = document.getElementById('twinWarningTitle');
  const twinText = document.getElementById('twinWarningText');
  const twinIcon = document.getElementById('twinWarningIcon');
  if (twinBanner) {
    twinBanner.style.borderColor = 'var(--border-strong)';
    twinBanner.style.background = 'var(--surface-sunken)';
  }
  if (twinIcon) twinIcon.textContent = 'ℹ️';
  if (twinTitle) {
    twinTitle.textContent = 'Model Status: Ready for Inspection';
    twinTitle.style.color = 'var(--text-main)';
  }
  if (twinText) {
    twinText.textContent = 'Upload a road surface photo and click "Upload & Inspect" to synthesize a real-time PyTorch cDCGAN digital twin.';
  }

  if (detectionRawImg) {
    detectionRawImg.src = '';
    detectionRawImg.style.display = 'none';
    const emptyDet = document.getElementById('emptyDetPlaceholder');
    if (emptyDet) emptyDet.style.display = 'flex';
  }
  const detAnnotated = document.getElementById('detectionAnnotatedImg');
  if (detAnnotated) {
    detAnnotated.src = '';
    detAnnotated.style.display = 'none';
  }

  // Reset Tab 4 details
  const detailDamageClass = document.getElementById('detailDamageClass');
  const detailConfidence = document.getElementById('detailConfidence');
  const detailSurfaceMetrics = document.getElementById('detailSurfaceMetrics');
  const detailRecommendation = document.getElementById('detailRecommendation');
  if (detailDamageClass) detailDamageClass.textContent = '--';
  if (detailConfidence) detailConfidence.textContent = '--';
  if (detailSurfaceMetrics) detailSurfaceMetrics.textContent = '--';
  if (detailRecommendation) {
    detailRecommendation.textContent = 'Upload an inspection photo on the Input tab to generate recommendations.';
    detailRecommendation.style.color = 'var(--text-main)';
  }

  // Reset stepper steps 2-5
  for (let s = 2; s <= 5; s++) {
    const stepEl = document.getElementById(`workflowStep${s}`);
    if (stepEl) stepEl.classList.remove('active');
  }
}

function setLoadingState(isLoading) {
  if (isLoading) {
    if (uploadBtn) {
      uploadBtn.disabled = true;
      const textSpan = uploadBtn.querySelector('.btn-text');
      if (textSpan) textSpan.textContent = 'Running AI Inspection...';
    }
    if (btnSpinner) btnSpinner.style.display = 'inline-block';
    if (dropZone) dropZone.classList.add('is-scanning');
  } else {
    if (uploadBtn) {
      uploadBtn.disabled = !selectedFile;
      const textSpan = uploadBtn.querySelector('.btn-text');
      if (textSpan) textSpan.textContent = 'Upload & Inspect';
    }
    if (btnSpinner) btnSpinner.style.display = 'none';
    if (dropZone) dropZone.classList.remove('is-scanning');
  }
}

function showAlert(type, message) {
  if (!feedbackAlert) return;
  feedbackAlert.className = `alert-box ${type}`;
  if (alertMessage) alertMessage.textContent = message;
  if (alertIcon) alertIcon.textContent = type === 'success' ? '✅' : '⚠️';
  feedbackAlert.style.display = 'block';
}

function hideAlert() {
  if (feedbackAlert) feedbackAlert.style.display = 'none';
}

// ==========================================================================
// 5. Before / After Slider Interaction
// ==========================================================================

const sliderComparisonBox = document.getElementById('sliderComparisonBox');
if (sliderRange && sliderComparisonBox) {
  sliderRange.addEventListener('input', (e) => {
    const val = e.target.value;
    sliderComparisonBox.style.setProperty('--split', `${val}%`);
  });
}

// ==========================================================================
// 6. View & Tab Switching (Landing Page vs Dashboard & Tabs)
// ==========================================================================

function showScreen(screen) {
  if (screen === 'dashboard') {
    if (landingView) landingView.style.display = 'none';
    if (dashboardView) dashboardView.style.display = 'flex';
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    if (landingView) landingView.style.display = 'block';
    if (dashboardView) dashboardView.style.display = 'none';
  }
}

function switchDashboardTab(tabName) {
  currentTab = tabName;
  showScreen('dashboard');

  // Deactivate all tab buttons and panels
  document.querySelectorAll('.sidebar-tab-btn').forEach(btn => {
    if (btn.dataset.tab === tabName) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });

  document.querySelectorAll('.tab-panel').forEach(panel => {
    if (panel.id === `tab-${tabName}`) {
      panel.classList.add('active');
    } else {
      panel.classList.remove('active');
    }
  });

  window.location.hash = `#dashboard/${tabName}`;
}

// Attach listeners to sidebar tab buttons
document.querySelectorAll('.sidebar-tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    if (target) switchDashboardTab(target);
  });
});

// Launch Dashboard Buttons
document.querySelectorAll('.btn-launch-dashboard').forEach(btn => {
  btn.addEventListener('click', (e) => {
    e.preventDefault();
    const tab = btn.dataset.tab || 'twin';
    switchDashboardTab(tab);
  });
});

// Back to Home / Landing Page
const backHomeBtn = document.getElementById('backHomeBtn');
if (backHomeBtn) {
  backHomeBtn.addEventListener('click', (e) => {
    e.preventDefault();
    window.location.hash = '#landing';
    showScreen('landing');
  });
}

// Handle URL Hash Navigation on load and change
function handleHashRoute() {
  const hash = window.location.hash;
  if (hash.startsWith('#dashboard')) {
    const parts = hash.split('/');
    const tab = parts[1] || 'twin';
    switchDashboardTab(tab);
  } else {
    showScreen('landing');
  }
}

window.addEventListener('hashchange', handleHashRoute);

// ==========================================================================
// 7. Interactive Feature Extensions (Variation Re-roll, Toggles, Plot Tabs)
// ==========================================================================

// 7a. Cycle Pixel-Aligned Digital Twin Modes (Repaired -> Elevation -> Structural)
const regenTwinBtn = document.getElementById('regenTwinBtn');
const twinModes = ['repaired', 'elevation', 'structural'];
if (regenTwinBtn) {
  regenTwinBtn.addEventListener('click', async () => {
    const dmgType = window.lastDetectedDamageType || 'pothole';
    window.twinModeIndex = ((window.twinModeIndex || 0) + 1) % twinModes.length;
    const nextMode = twinModes[window.twinModeIndex];

    regenTwinBtn.disabled = true;
    regenTwinBtn.textContent = `⏳ Rendering ${nextMode.toUpperCase()} Twin...`;
    try {
      const seed = Math.floor(Math.random() * 999999);
      let res;
      if (selectedFile) {
        const fd = new FormData();
        fd.append('image', selectedFile);
        fd.append('damage_type', dmgType);
        fd.append('mode', nextMode);
        fd.append('seed', String(seed));
        fd.append('bounding_boxes', JSON.stringify(window.lastBoundingBoxes || []));
        res = await fetch(`${BACKEND_BASE_URL}/api/gan/generate`, { method: 'POST', body: fd });
      } else {
        res = await fetch(`${BACKEND_BASE_URL}/api/gan/generate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ damage_type: dmgType, count: 1, seed: seed })
        });
      }
      if (res.ok) {
        const data = await res.json();
        if (data.images && data.images[0]) {
          const twinObj = data.images[0];
          const ganImg = document.getElementById('ganSliderImg');
          const twinTitle = document.getElementById('twinWarningTitle');
          const twinText = document.getElementById('twinWarningText');
          const twinTagLabel = document.getElementById('twinTagLabel');
          if (ganImg) {
            ganImg.src = twinObj.image_base64;
            ganImg.style.display = 'block';
          }
          if (twinTagLabel && twinObj.mode_label) twinTagLabel.textContent = twinObj.mode_label;
          if (twinTitle && twinObj.mode_label) twinTitle.textContent = `${twinObj.mode_label}: ${dmgType.toUpperCase()}`;
          if (twinText) twinText.textContent = `Switched to ${twinObj.mode_label || 'Synthetic Twin'} (${twinObj.width}x${twinObj.height}px).`;
          showAlert('success', `✨ Rendered ${twinObj.mode_label || nextMode} variation!`);
        }
      }
    } catch (err) {
      console.warn('Twin regen error:', err);
    } finally {
      regenTwinBtn.disabled = false;
      regenTwinBtn.textContent = '🎲 Synthesize Alternate Twin Variation';
    }
  });
}

// 7b. Defect Detection Bounding Box & Mask Toggles
const toggleBoxes = document.getElementById('toggleBoxes');
const toggleMasks = document.getElementById('toggleMasks');

function updateDetectionOverlay() {
  const detAnnotated = document.getElementById('detectionAnnotatedImg');
  const detRaw = document.getElementById('detectionRawImg');
  const emptyDet = document.getElementById('emptyDetPlaceholder');
  const pred = window.lastPrediction;
  if (!detAnnotated || !detRaw || !pred) return;

  const showBoxes = toggleBoxes ? toggleBoxes.checked : true;
  const showMasks = toggleMasks ? toggleMasks.checked : true;

  if (!showBoxes && !showMasks) {
    detAnnotated.style.display = 'none';
    detRaw.style.display = 'block';
  } else {
    let chosenSrc = pred.annotated_image_base64;
    if (showBoxes && !showMasks && pred.annotated_boxes_only_base64) {
      chosenSrc = pred.annotated_boxes_only_base64;
    } else if (!showBoxes && showMasks && pred.annotated_masks_only_base64) {
      chosenSrc = pred.annotated_masks_only_base64;
    }
    if (chosenSrc) detAnnotated.src = chosenSrc;
    detAnnotated.style.display = 'block';
    detRaw.style.display = 'none';
  }
  if (emptyDet) emptyDet.style.display = 'none';
}

if (toggleBoxes) toggleBoxes.addEventListener('change', updateDetectionOverlay);
if (toggleMasks) toggleMasks.addEventListener('change', updateDetectionOverlay);

// 7c. Research Evaluation Plot Gallery Switcher
document.querySelectorAll('.plot-tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.plot-tab-btn').forEach(b => {
      b.classList.remove('active');
      b.style.background = 'var(--surface-sunken)';
      b.style.color = 'var(--text-main)';
      b.style.borderColor = 'var(--border-strong)';
    });
    btn.classList.add('active');
    btn.style.background = '#10B981';
    btn.style.color = 'white';
    btn.style.borderColor = '#10B981';

    const plotFile = btn.dataset.plot;
    const evalPlotImg = document.getElementById('evalPlotImg');
    if (evalPlotImg && plotFile) {
      evalPlotImg.src = `${BACKEND_BASE_URL}/api/evaluation/plots/${plotFile}`;
    }
  });
});

// Initial application load
document.addEventListener('DOMContentLoaded', () => {
  checkBackendHealth();
  setInterval(checkBackendHealth, 15000);
  handleHashRoute();

  // Set evaluation plot initial URL with dynamic base
  const evalPlotImg = document.getElementById('evalPlotImg');
  if (evalPlotImg) {
    evalPlotImg.src = `${BACKEND_BASE_URL}/api/evaluation/plots/metrics_comparison.png`;
  }
});
