/* Provider OCR Tool - Application JavaScript */

document.addEventListener('DOMContentLoaded', function() {
  const uploadSection = document.getElementById('uploadSection');
  const resultsSection = document.getElementById('resultsSection');
  const fileInput = document.getElementById('fileInput');
  const formTypeSelect = document.getElementById('formTypeSelect');
  const formTypeSection = document.getElementById('formTypeSection');
  const apiParamsSection = document.getElementById('apiParamsSection');
  const taxIdInput = document.getElementById('taxIdInput');
  const taxIdQueryText = document.getElementById('taxIdQueryText');
  const taxIdMatched = document.getElementById('taxIdMatched');
  const providerName = document.getElementById('providerName');
  const providerDetails = document.getElementById('providerDetails');
  const npiDisplay = document.getElementById('npiDisplay');
  const caqhDisplay = document.getElementById('caqhDisplay');
  const taxProfilesList = document.getElementById('taxProfilesList');
  const lowConfidenceList = document.getElementById('lowConfidenceList');
  const notesList = document.getElementById('notesList');
  const taxProfilesCard = document.getElementById('taxProfilesCard');
  const lowConfidenceCard = document.getElementById('lowConfidenceCard');
  const notesCard = document.getElementById('notesCard');
  const detectionCard = document.getElementById('detectionCard');
  const detectedForm = document.getElementById('detectedForm');
  const detectionConfidence = document.getElementById('detectionConfidence');
  const inputMode = document.getElementById('inputMode');
  const ocrPages = document.getElementById('ocrPages');
  const matchedPatterns = document.getElementById('matchedPatterns');

  let currentFormType = 'auto';
  let currentTaxId = '';

  // Show/hide form type chooser
  function toggleFormTypeSection(show) {
    if (show === undefined) {
      formTypeSection.style.display = 'block';
    } else {
      formTypeSection.style.display = show ? 'block' : 'none';
    }
  }

  // Show/hide API params
  function toggleApiParams(show) {
    apiParamsSection.style.display = show ? 'block' : 'none';
  }

  // Show results section
  function showResults() {
    resultsSection.style.display = 'block';
  }

  // Update UI from extraction result
  function updateFromResult(result) {
    // Reset UI
    taxProfilesList.innerHTML = '—';
    lowConfidenceList.innerHTML = '—';
    notesList.innerHTML = '—';

    if (result.error) {
      alert('Error: ' + result.error);
      return;
    }

    // Provider name
    const name = result.provider?.name || 'Unknown';
    providerName.textContent = name;

    // NPI and CAQH ID
    npiDisplay.textContent = result.provider?.npi || '—';
    caqhDisplay.textContent = result.provider?.caqh_id || '—';

    // Tax ID info
    currentTaxId = result.taxIdQuery || '';
    taxIdQueryText.textContent = currentTaxId || '—';
    taxIdMatched.textContent = result.queryMatched ? 'Yes' : 'No';

    // Form detection info
    const formType = result.formType || {};
    const detection = formType.detectionDetails || {};
    const inputModeValue = formType.inputMode || 'unknown';
    const confidence = formType.confidence || 0;
    const matchedPatternsList = detection.matched_patterns || [];

    detectedForm.textContent = formType.label || formType.key || '—';
    detectionConfidence.textContent = (confidence * 100).toFixed(1) + '%';
    inputMode.textContent = inputModeValue.charAt(0).toUpperCase() + inputModeValue.slice(1);
    ocrPages.textContent = detection.ocr_pages?.length || 0;
    matchedPatterns.textContent = matchedPatternsList.length > 0 
      ? matchedPatternsList.map(p => `${p.pattern} (${(p.confidence*100).toFixed(0)}%)`).join(', ')
      : 'None';

    detectionCard.style.display = 'block';

    // Tax ID info
    currentTaxId = result.taxIdQuery || '';
    taxIdQueryText.textContent = currentTaxId || '—';
    taxIdMatched.textContent = result.queryMatched ? 'Yes' : 'No';

    // Tax profiles
    const taxProfiles = result.taxProfiles || [];
    if (taxProfiles.length === 0) {
      taxProfilesList.textContent = 'No tax ID profiles found.';
    } else {
      taxProfilesList.innerHTML = '';
      taxProfilesCard.style.display = 'block';
      taxProfiles.forEach(profile => {
        const li = document.createElement('li');
        const roles = profile.roles.join(', ') || '—';
        li.innerHTML = `<strong>Tax ID: ${profile.taxId}</strong> | Roles: ${roles} | Locations: ${profile.totalLocations}`;
        taxProfilesList.appendChild(li);
      });
    }

    // Low-confidence notes
    const lowConfNotes = result.lowConfidence || [];
    if (lowConfNotes.length === 0) {
      lowConfidenceList.textContent = '—';
    } else {
      lowConfidenceCard.style.display = 'block';
      lowConfidenceList.innerHTML = '';
      lowConfNotes.slice(0, 10).forEach(note => {
        const li = document.createElement('li');
        li.textContent = note.substring(0, 200) + (note.length > 200 ? '…' : '');
        lowConfidenceList.appendChild(li);
      });
    }

    // Notes
    const notes = result.notes || [];
    if (notes.length === 0) {
      notesList.textContent = '—';
    } else {
      notesCard.style.display = 'block';
      notesList.innerHTML = '';
      notes.slice(0, 10).forEach(note => {
        const li = document.createElement('li');
        li.textContent = note.substring(0, 200) + (note.length > 200 ? '…' : '');
        notesList.appendChild(li);
      });
    }
  }

  // Handle file upload
  function handleFileSelect(event) {
    const files = event.target.files || [];
    if (!files.length) return;

    // Show form type section and API params
    toggleFormTypeSection(true);
    toggleApiParams(true);

    // Build FormData and send to API
    const formData = new FormData();
    formData.append('files', files[0]); // For simplicity, process first file

    // Add formType if not auto
    if (currentFormType !== 'auto') {
      formData.append('formType', currentFormType);
    }

    // Add tax ID if provided
    const taxId = taxIdInput.value.trim();
    if (taxId) {
      formData.append('taxId', taxId);
    }

    // Show loading state
    uploadSection.classList.add('loading');
    resultsSection.style.display = 'none';

    fetch('/api/extract', {
      method: 'POST',
      body: formData
    })
    .then(response => response.json())
    .then(result => {
      uploadSection.classList.remove('loading');
      updateFromResult(result);
      showResults();
    })
    .catch(error => {
      uploadSection.classList.remove('loading');
      console.error('Error:', error);
      alert('Server error. Check console for details.');
    });
  }

  // Form type change
  formTypeSelect.addEventListener('change', function() {
    currentFormType = this.value;
    // If changed from auto, show API params
    if (currentFormType !== 'auto') {
      toggleApiParams(true);
    }
  });

  // Tax ID input change
  taxIdInput.addInput(function() {
    // Enable/disable based on whether tax ID is provided
    // No strict enabling/disabling needed; just pass to API
  });

  // File input change
  fileInput.addEventListener('change', handleFileSelect);

  // Drag and drop
  const dragArea = uploadSection;
  ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dragArea.addEventListener(eventName, preventDefaults, false);
  });

  function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
  }

  ['dragenter', 'dragover'].forEach(eventName => {
    dragArea.addEventListener(eventName, function() {
      dragArea.classList.add('drag-over');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dragArea.addEventListener(eventName, function() {
      dragArea.classList.remove('drag-over');
    }, false);
  });

  // Handle drop
  dragArea.addEventListener('drop', function(e) {
    const files = e.dataTransfer.files;
    if (files.length) {
      fileInput.files = files;
      handleFileSelect({ target: { files } });
    }
  });

  // Initial state
  toggleFormTypeSection(false);
  toggleApiParams(false);
  resultsSection.style.display = 'none';
});
