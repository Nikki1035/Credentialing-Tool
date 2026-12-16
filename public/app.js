/* Provider OCR Tool - Application JavaScript */

document.addEventListener('DOMContentLoaded', function() {
  const uploadSection = document.getElementById('uploadSection');
  const resultsSection = document.getElementById('resultsSection');
  const fileInput = document.getElementById('fileInput');
  const formTypeSelect = document.getElementById('formTypeSelect');
  const taxIdInput = document.getElementById('taxIdInput');
  const taxIdQueryText = document.getElementById('taxIdQueryText');
  const taxIdMatched = document.getElementById('taxIdMatched');
  const providerName = document.getElementById('providerName');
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
  const selectedFiles = document.getElementById('selectedFiles');
  const statusText = document.getElementById('statusText');
  const serverWarning = document.getElementById('serverWarning');

  // Works even if user double-clicks index.html (file://) — send to local server.
  const API_BASE = (window.location.protocol === 'file:')
    ? 'http://127.0.0.1:5000'
    : '';
  if (window.location.protocol === 'file:' && serverWarning) {
    serverWarning.style.display = 'block';
  }

  function setStatus(msg) { if (statusText) statusText.textContent = msg; }

  function showResults() { resultsSection.style.display = 'block'; }

  function updateFromResult(result) {
    taxProfilesList.innerHTML = '—';
    lowConfidenceList.innerHTML = '—';
    notesList.innerHTML = '—';

    if (result.error) {
      setStatus('Error: ' + result.error);
      alert('Error: ' + result.error);
      return;
    }

    const provider = result.provider || {};
    providerName.textContent = provider.name || provider.provider_name || provider.full_name || 'Unknown';
    npiDisplay.textContent = 'NPI: ' + (provider.npi || provider.individual_npi || '—');
    caqhDisplay.textContent = 'CAQH ID: ' + (provider.caqh_id || provider.caqhId || '—');

    taxIdQueryText.textContent = result.taxIdQuery || '—';
    taxIdMatched.textContent = result.queryMatched ? 'Yes' : 'No';

    const formType = result.formType || {};
    const detection = formType.detectionDetails || {};
    const inputModeValue = formType.inputMode || 'unknown';
    const confidence = formType.confidence || 0;
    const matchedPatternsList = detection.matched_patterns || [];

    if (detectedForm) detectedForm.textContent = formType.label || formType.key || '—';
    if (detectionConfidence) detectionConfidence.textContent = (confidence * 100).toFixed(1) + '%';
    if (inputMode) inputMode.textContent = inputModeValue.charAt(0).toUpperCase() + inputModeValue.slice(1);
    if (ocrPages) ocrPages.textContent = (detection.ocr_pages || []).length || 0;
    if (matchedPatterns) matchedPatterns.textContent = matchedPatternsList.length > 0
      ? matchedPatternsList.map(p => p.pattern + ' (' + (p.confidence*100).toFixed(0) + '%)').join(', ')
      : 'None';
    if (detectionCard) detectionCard.style.display = 'block';

    const taxProfiles = result.taxProfiles || [];
    if (taxProfiles.length === 0) {
      taxProfilesList.textContent = 'No tax ID profiles found.';
    } else {
      taxProfilesList.innerHTML = '';
      taxProfilesCard.style.display = 'block';
      taxProfiles.forEach(profile => {
        const li = document.createElement('li');
        const roles = (profile.roles || []).join(', ') || '—';
        const strong = document.createElement('strong');
        strong.textContent = 'Tax ID: ' + profile.taxId;
        li.appendChild(strong);
        li.appendChild(document.createTextNode(' | Roles: ' + roles + ' | Locations: ' + profile.totalLocations));
        taxProfilesList.appendChild(li);
      });
    }

    const lowConfNotes = result.lowConfidence || [];
    if (lowConfNotes.length === 0) {
      lowConfidenceList.textContent = '—';
    } else {
      lowConfidenceCard.style.display = 'block';
      lowConfidenceList.innerHTML = '';
      lowConfNotes.slice(0, 25).forEach(note => {
        const li = document.createElement('li');
        li.textContent = String(note).substring(0, 300);
        lowConfidenceList.appendChild(li);
      });
    }

    const notes = result.notes || [];
    if (notes.length === 0) {
      notesList.textContent = '—';
    } else {
      notesCard.style.display = 'block';
      notesList.innerHTML = '';
      notes.slice(0, 25).forEach(note => {
        const li = document.createElement('li');
        li.textContent = String(note).substring(0, 300);
        notesList.appendChild(li);
      });
    }
  }

  function extractFiles(files) {
    if (!files || !files.length) return;
    const names = Array.from(files).map(f => f.name).join(', ');
    if (selectedFiles) selectedFiles.textContent = 'Selected: ' + names;
    setStatus('Uploading and extracting… this can take a minute for scanned/handwritten PDFs.');

    const formData = new FormData();
    Array.from(files).forEach(f => formData.append('files', f));

    // Read values at submit time (not stale cached variables)
    const ft = formTypeSelect ? formTypeSelect.value : 'auto';
    if (ft && ft !== 'auto') formData.append('formType', ft);

    const taxId = taxIdInput ? taxIdInput.value.trim() : '';
    if (taxId) formData.append('taxId', taxId);

    uploadSection.classList.add('loading');
    resultsSection.style.display = 'none';

    fetch(API_BASE + '/api/extract', { method: 'POST', body: formData })
      .then(async response => {
        const text = await response.text();
        let data;
        try { data = JSON.parse(text); } catch (e) { throw new Error('Server returned non-JSON (HTTP ' + response.status + '): ' + text.slice(0, 200)); }
        if (!response.ok) throw new Error(data.error || ('HTTP ' + response.status));
        return data;
      })
      .then(result => {
        uploadSection.classList.remove('loading');
        setStatus('Done.');
        // Multi-file response shape: {results:[...]} — show the first for now, note count
        if (result.results && Array.isArray(result.results)) {
          if (result.results.length > 1) setStatus('Done. Processed ' + result.results.length + ' files — showing first result.');
          updateFromResult(result.results[0] || {});
        } else {
          updateFromResult(result);
        }
        showResults();
      })
      .catch(error => {
        uploadSection.classList.remove('loading');
        console.error('Error:', error);
        setStatus('Failed: ' + error.message + ' — Is the server running? Start it with: python server.py  (then open http://127.0.0.1:5000/)');
        alert('Upload failed: ' + error.message + '\n\nMake sure the server is running (python server.py) and the page is open at http://127.0.0.1:5000/');
      });
  }

  // File picker change
  fileInput.addEventListener('change', function() { extractFiles(fileInput.files); });

  // Clicking the dashed area (but not the dropdowns/inputs inside) opens the picker
  uploadSection.addEventListener('click', function(e) {
    if (e.target === uploadSection || e.target.tagName === 'P' || e.target.tagName === 'H2') {
      fileInput.click();
    }
  });

  // Drag and drop
  function preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }
  ['dragenter','dragover','dragleave','drop'].forEach(n => uploadSection.addEventListener(n, preventDefaults, false));
  ['dragenter','dragover'].forEach(n => uploadSection.addEventListener(n, () => uploadSection.classList.add('drag-over'), false));
  ['dragleave','drop'].forEach(n => uploadSection.addEventListener(n, () => uploadSection.classList.remove('drag-over'), false));
  uploadSection.addEventListener('drop', function(e) { extractFiles(e.dataTransfer.files); });

  resultsSection.style.display = 'none';
});
