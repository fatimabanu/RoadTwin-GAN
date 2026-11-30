/**
 * RoadTwin-GAN Master Client Script
 * Communicates with Flask Backend via REST APIs (/api/health, /api/upload)
 * Handles View Navigation (Landing vs Dashboard), Tabs, Before/After Slider, and State Sync
 */

// Configuration: Default Flask backend URL
const BACKEND_BASE_URL = 'http://127.0.0.1:5000';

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
        showAlert(
          'success',
          `✔️ Image validated by OpenCV! Note: Actual GAN & Defect models are pending integration.`
        );

        // Display OpenCV image metadata
        if (metaWidth) metaWidth.textContent = `${data.file_info.width_px} px`;
        if (metaHeight) metaHeight.textContent = `${data.file_info.height_px} px`;
        if (metaChannels) metaChannels.textContent = `${data.file_info.channels}`;
        if (metaSize) metaSize.textContent = `${data.file_info.size_kb} KB`;
        if (metadataSection) metadataSection.style.display = 'block';

        // Update workflow stepper active state
        const step2 = document.getElementById('workflowStep2');
        if (step2) step2.classList.add('active');

        console.info('Backend Response:', data);
        console.info('AI Integration Status:', data.ai_integration.message);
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
  if (fileInput) fileInput.value = '';
  if (imagePreview) imagePreview.src = '';
  if (dropZonePrompt) dropZonePrompt.style.display = 'block';
  if (previewContainer) previewContainer.style.display = 'none';
  if (uploadBtn) uploadBtn.disabled = true;
  if (metadataSection) metadataSection.style.display = 'none';
  hideAlert();

  // Reset slider views
  if (rawSliderImg) {
    rawSliderImg.src = '';
    rawSliderImg.style.display = 'none';
    const emptyRaw = document.getElementById('emptyRawPlaceholder');
    if (emptyRaw) emptyRaw.style.display = 'flex';
  }

  if (detectionRawImg) {
    detectionRawImg.src = '';
    detectionRawImg.style.display = 'none';
    const emptyDet = document.getElementById('emptyDetPlaceholder');
    if (emptyDet) emptyDet.style.display = 'flex';
  }
}

function setLoadingState(isLoading) {
  if (isLoading) {
    if (uploadBtn) {
      uploadBtn.disabled = true;
      const textSpan = uploadBtn.querySelector('.btn-text');
      if (textSpan) textSpan.textContent = 'Validating (OpenCV)...';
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

if (sliderRange && sliderLayerAfter && sliderHandle) {
  sliderRange.addEventListener('input', (e) => {
    const val = e.target.value;
    sliderLayerAfter.style.width = `${val}%`;
    sliderHandle.style.right = `${100 - val}%`;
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

// Initial application load
document.addEventListener('DOMContentLoaded', () => {
  checkBackendHealth();
  setInterval(checkBackendHealth, 15000);
  handleHashRoute();
});
