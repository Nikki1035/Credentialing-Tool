/* Provider OCR Tool - Application JavaScript */

document.addEventListener('DOMContentLoaded', function() {
  const uploadSection = document.getElementById('uploadSection');
  const resultsSection = document.getElementById('resultsSection');
  const fileInput = document.getElementById('fileInput');
  const formTypeSelect = document.getElementById('formTypeSelect');
  const inputTypeSelect = document.getElementById('inputTypeSelect');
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

  // Populate the form-type dropdown from the server registry (falls back to the
  // static options already in the HTML if the server is unreachable).
  function loadFormTypes() {
    fetch(API_BASE + '/api/forms')
      .then(r => r.ok ? r.json() : Promise.reject(new Error('HTTP ' + r.status)))
      .then(data => {
        if (!formTypeSelect || !data || !Array.isArray(data.options)) return;
        const current = formTypeSelect.value;
        formTypeSelect.innerHTML = '';
        const auto = document.createElement('option');
        auto.value = 'auto'; auto.textContent = 'Auto-detect';
        formTypeSelect.appendChild(auto);
        data.options.forEach(o => {
          const opt = document.createElement('option');
          opt.value = o.key; opt.textContent = o.label;
          formTypeSelect.appendChild(opt);
        });
        if (current) formTypeSelect.value = current;
      })
      .catch(() => { /* keep static options */ });
  }
  loadFormTypes();

  let lastResult = null;
  let allResults = [];

  const allResultsCards = document.getElementById('allResultsCards');
  const statsLine = document.getElementById('statsLine');
  const sessionSearch = document.getElementById('sessionSearch');

  function resultLocationCount(r) {
    let n = 0;
    (r.taxProfiles || []).forEach(tp => { n += (tp.locations || []).length; });
    if (!n) {
      const p = r.provider || {};
      n = (p.primary_location ? 1 : 0) + (p.secondary_locations || []).length +
          (!((p.secondary_locations||[]).length) && p.secondary_location ? 1 : 0) +
          (p.covering_locations || []).length;
    }
    return n;
  }

  function renderSessionCards(filter) {
    if (!allResultsCards) return;
    const q = (filter || '').trim().toLowerCase();
    allResultsCards.innerHTML = '';
    if (!allResults.length) {
      allResultsCards.innerHTML = '<p class="subtle">No extractions yet this session.</p>';
    }
    let shown = 0;
    allResults.forEach((r, idx) => {
      const p = r.provider || {};
      const hay = JSON.stringify(r).toLowerCase();
      if (q && !hay.includes(q)) return;
      shown++;
      const div = document.createElement('div');
      div.className = 'session-card-item' + (r === lastResult ? ' active' : '');
      const isRef = (r.formType || {}).kind === 'reference' || r.status === 'reference';
      const title = document.createElement('strong');
      title.textContent = p.name || p.provider_name || p.full_name ||
        (isRef ? ((r.formType || {}).label || 'Reference document') : 'Unknown');
      div.appendChild(title);
      div.appendChild(document.createTextNode(
        ' | NPI: ' + (p.individual_npi || p.npi || '—') +
        ' | Tax ID: ' + (p.tax_id || r.taxIdQuery || '—') +
        ' | Locations: ' + resultLocationCount(r) +
        ' | ' + ((r.formType || {}).inputMode || '') +
        ' | ' + (r.fileName || '')));
      div.addEventListener('click', () => updateFromResult(r));
      allResultsCards.appendChild(div);
    });
    if (allResults.length && !shown) allResultsCards.innerHTML = '<p class="subtle">No providers match your search.</p>';
    if (statsLine) {
      const locs = allResults.reduce((s, r) => s + resultLocationCount(r), 0);
      const taxIds = new Set();
      allResults.forEach(r => (r.taxIdsFound || []).forEach(t => taxIds.add(t)));
      statsLine.textContent = 'Providers: ' + allResults.length + ' | Locations: ' + locs + ' | Tax IDs: ' + taxIds.size +
        (taxIds.size ? ' (' + Array.from(taxIds).join(', ') + ')' : '');
    }
  }

  function addResultsToSession(list) {
    (list || []).forEach(r => { if (r && !r.error) allResults.push(r); });
    renderSessionCards(sessionSearch ? sessionSearch.value : '');
  }

  if (sessionSearch) sessionSearch.addEventListener('input', () => renderSessionCards(sessionSearch.value));

  const downloadExcelBtn = document.getElementById('downloadExcelBtn');
  const downloadCsvBtn = document.getElementById('downloadCsvBtn');
  const downloadJsonBtn = document.getElementById('downloadJsonBtn');

  // Export file naming: "{Provider Full Name}.{ext}" when every exported
  // result resolves to the same provider; otherwise the generic fallback.
  function providerExportName(res) {
    const p = (res && res.provider) || {};
    let nm = String(p.provider_name || p.full_name || p.name || '').trim();
    if (!nm) {
      nm = (String(p.first_name || '').trim() + ' ' + String(p.last_name || '').trim())
        .replace(/\s+/g, ' ').trim();
    }
    return nm;
  }
  function safeFileStem(name, fallback) {
    const s = String(name || '')
      .replace(/[\\/:*?"<>|]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/^[. ]+|[. ]+$/g, '');
    return (s || fallback).slice(0, 120);
  }
  function exportFileName(results, ext, fallback) {
    const names = (results || []).map(providerExportName);
    if (names.length && names[0] && names.every(n => n === names[0])) {
      return safeFileStem(names[0], fallback) + ext;
    }
    return fallback + ext;
  }

  // Old export format (Provider Data Manager.html): one row per location
  if (downloadCsvBtn) downloadCsvBtn.addEventListener('click', function() {
    if (!lastResult && !allResults.length) { alert('Extract a form first.'); return; }
    const q = v => {
      let s = String(v === null || v === undefined ? '' : v);
      if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
      return '"' + s.replace(/"/g, '""') + '"';
    };
    // Street number + street + suite together.
    const fullAddress = loc => [loc.street, loc.suite]
      .filter(v => v !== null && v !== undefined && String(v).trim() !== '')
      .map(v => String(v).trim()).join(' ');
    const normalizeRole = role => {
      const r = (role || '').toLowerCase();
      return (r === 'additional' || r === 'secondary') ? 'secondary' : role || '';
    };
    // New column order per work.md 0.1.5:
    // Office Name, Group NPI, Tax ID, Address, City, State, Zip, Phone, Fax,
    // Office Manager, Office Hours, Office Email, Role, Confidence, Pages
    let csv = 'Office Name,Group NPI,Tax ID,Address,City,State,Zip,Phone,Fax,Office Manager,Office Hours,Office Email,Role,Confidence,Pages\n';
    const toExport = allResults.length ? allResults : [lastResult];
    toExport.forEach(res => {
      const p = res.provider || {};
      const row = (taxId, loc) => {
        const officeName = loc.practice_name || p.practice_name || '';
        const groupNPIs = loc.group_npis || (loc.group_npi ? [loc.group_npi] : []);
        const groupNPI = groupNPIs.length ? groupNPIs.join(', ') : (p.group_npi || '');
        return [
          officeName,
          groupNPI,
          taxId || loc.tax_id || '',
          fullAddress(loc || {}),
          loc.city || '',
          loc.state || '',
          loc.zip || loc.zip_code || '',
          loc.phone || '',
          loc.fax || '',
          loc.office_manager || '',
          loc.hours || '',
          loc.email || '',
          normalizeRole(loc.role),
          loc.confidence || '',
          (loc.pages || []).join(', ')
        ].map(q).join(',') + '\n';
      };
      let n = 0;
      (res.taxProfiles || []).forEach(tp => (tp.locations || []).forEach(loc => { csv += row(tp.taxId, loc); n++; }));
      if (!n) {
        if (p.primary_location) { csv += row(p.tax_id, p.primary_location); }
        (p.secondary_locations || []).forEach(loc => { csv += row(p.tax_id, loc); });
        if (!(p.secondary_locations||[]).length && p.secondary_location) csv += row(p.tax_id, p.secondary_location);
        (p.covering_locations || []).forEach(loc => { csv += row(p.tax_id, loc); });
      }
    });
    const a = document.createElement('a');
    const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
    a.href = url;
    a.download = exportFileName(toExport, '.csv', 'provider_data_export'); a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  const providerDetailsTable = document.getElementById('providerDetailsTable');
  const locationsList = document.getElementById('locationsList');
  const rawJsonPre = document.getElementById('rawJsonPre');

  function flatten(obj, prefix, out) {
    out = out || {};
    if (obj === null || obj === undefined) return out;
    if (Array.isArray(obj)) {
      obj.forEach((v, i) => flatten(v, prefix + '[' + i + ']', out));
    } else if (typeof obj === 'object') {
      Object.keys(obj).forEach(k => flatten(obj[k], prefix ? prefix + '.' + k : k, out));
    } else if (obj !== '' && obj !== null) {
      out[prefix] = obj;
    }
    return out;
  }

  function renderProviderDetails(provider) {
    if (!providerDetailsTable) return;
    const flat = flatten(provider || {}, '', {});
    providerDetailsTable.innerHTML = '';
    const keys = Object.keys(flat).sort();
    if (!keys.length) { providerDetailsTable.innerHTML = '<tr><td colspan="2">No provider fields extracted.</td></tr>'; return; }
    keys.forEach(k => {
      const tr = document.createElement('tr');
      const td1 = document.createElement('td'); td1.textContent = k;
      const td2 = document.createElement('td'); td2.textContent = String(flat[k]);
      tr.appendChild(td1); tr.appendChild(td2);
      providerDetailsTable.appendChild(tr);
    });
  }

  function locationCard(title, loc) {
    const div = document.createElement('div');
    div.className = 'location-detail';
    const h = document.createElement('h4'); h.textContent = title; div.appendChild(h);
    const flat = flatten(loc || {}, '', {});
    Object.keys(flat).sort().forEach(k => {
      const row = document.createElement('div');
      const lab = document.createElement('span'); lab.className = 'detection-label'; lab.textContent = k + ':';
      row.appendChild(lab);
      row.appendChild(document.createTextNode(String(flat[k])));
      div.appendChild(row);
    });
    return div;
  }

  function renderLocations(result) {
    if (!locationsList) return;
    locationsList.innerHTML = '';
    let count = 0;
    (result.taxProfiles || []).forEach(tp => {
      (tp.locations || []).forEach(loc => {
        const tid = tp.taxId || loc.tax_id || '';
        locationsList.appendChild(locationCard(
          (loc.role || 'location') + (loc.location_number ? ' #' + loc.location_number : '') +
          ' — Tax ID ' + (tid || 'Unspecified'), loc));
        count++;
      });
    });
    if (!count) {
      const p = result.provider || {};
      const hasVal = loc => loc && Object.values(loc).some(v => v !== null && v !== undefined && v !== '');
      if (hasVal(p.primary_location)) { locationsList.appendChild(locationCard('primary', p.primary_location)); count++; }
      (p.secondary_locations || []).forEach((loc, i) => { if (hasVal(loc)) { locationsList.appendChild(locationCard('secondary ' + (i+1), loc)); count++; } });
      if (hasVal(p.secondary_location) && !(p.secondary_locations || []).length) { locationsList.appendChild(locationCard('secondary', p.secondary_location)); count++; }
      (p.covering_locations || []).forEach((loc, i) => { if (hasVal(loc)) { locationsList.appendChild(locationCard('covering ' + (loc.location_number || (i+1)), loc)); count++; } });
    }
    if (!count) locationsList.textContent = 'No locations extracted.';
  }

  if (downloadJsonBtn) downloadJsonBtn.addEventListener('click', function() {
    if (!lastResult) { alert('Extract a form first.'); return; }
    const blob = new Blob([JSON.stringify(lastResult, null, 2)], {type: 'application/json'});
    const a = document.createElement('a');
    const url = URL.createObjectURL(blob);
    a.href = url;
    a.download = exportFileName([lastResult], '.json', 'provider_extraction'); a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  if (downloadExcelBtn) downloadExcelBtn.addEventListener('click', function() {
    if (!lastResult) { alert('Extract a form first.'); return; }
    setStatus('Building Excel file…');
    fetch(API_BASE + '/api/export-excel', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(allResults.length > 1 ? {results: allResults} : lastResult)
    }).then(async r => {
      if (!r.ok) throw new Error('Excel export failed (HTTP ' + r.status + ')');
      const blob = await r.blob();
      const a = document.createElement('a');
      const results = allResults.length > 1 ? allResults : [lastResult];
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = exportFileName(results, '.xlsx', 'provider_extraction'); a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatus('Excel downloaded: ' + a.download);
    }).catch(e => { console.error(e); setStatus('Excel export failed: ' + e.message); alert('Excel export failed: ' + e.message); });
  });

  function setStatus(msg) { if (statusText) statusText.textContent = msg; }

  function showResults() { resultsSection.style.display = 'block'; }

  function updateFromResult(result) {
    if (result.error) {
      setStatus('Error: ' + result.error);
      alert('Error: ' + result.error);
      return;
    }

    lastResult = result;
    if (rawJsonPre) rawJsonPre.textContent = JSON.stringify(result, null, 2);
    renderProviderDetails(result.provider || {});
    renderLocations(result);
    taxProfilesList.innerHTML = '—';
    lowConfidenceList.innerHTML = '—';
    notesList.innerHTML = '—';
    taxProfilesCard.style.display = 'none';
    lowConfidenceCard.style.display = 'none';
    notesCard.style.display = 'none';

    // Reference documents (code lists, bulletins, instruction guides) carry no
    // provider data — show a clear notice instead of an empty provider card.
    const _ft = result.formType || {};
    if (_ft.kind === 'reference' || result.status === 'reference') {
      const ref = result.reference || {};
      providerName.textContent = ref.title || _ft.label || 'Reference document';
      npiDisplay.textContent = 'NPI: —';
      caqhDisplay.textContent = 'CAQH ID: —';
      taxIdQueryText.textContent = result.taxIdQuery || '—';
      taxIdMatched.textContent = '—';
      providerDetailsTable.innerHTML =
        '<tr><td colspan="2">Reference document — no provider data extracted.</td></tr>';
      locationsList.textContent = 'No locations (reference document).';
      taxProfilesList.textContent = 'Not applicable (reference document).';
      lowConfidenceList.textContent = '—';
      notesList.innerHTML = '';
      const refNotes = (result.notes && result.notes.length)
        ? result.notes : ['Reference document — no provider data extracted.'];
      refNotes.forEach(n => { const li = document.createElement('li'); li.textContent = String(n); notesList.appendChild(li); });
      notesCard.style.display = 'block';
      detectedForm.textContent = _ft.label || _ft.key || '—';
      detectionConfidence.textContent = ((_ft.confidence || 0) * 100).toFixed(1) + '%';
      inputMode.textContent = (_ft.inputMode || 'unknown').charAt(0).toUpperCase() + (_ft.inputMode || 'unknown').slice(1);
      if (ocrPages) ocrPages.textContent = '—';
      if (matchedPatterns) matchedPatterns.textContent = '—';
      detectionCard.style.display = 'block';
      renderSessionCards(sessionSearch ? sessionSearch.value : '');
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
        strong.textContent = 'Tax ID: ' + (profile.taxId || 'Unspecified');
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

    renderSessionCards(sessionSearch ? sessionSearch.value : '');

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

    const it = inputTypeSelect ? inputTypeSelect.value : 'auto';
    if (it && it !== 'auto') formData.append('inputStyle', it);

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
        // Multi-file response shape: {results:[...]} — accumulate all in session list
        if (result.results && Array.isArray(result.results)) {
          if (result.results.length > 1) setStatus('Done. Processed ' + result.results.length + ' files — showing first result, all are in the session list below.');
          const firstValid = result.results.find(r => r && !r.error) || result.results[0] || {};
          updateFromResult(firstValid);
          addResultsToSession(result.results);
        } else {
          updateFromResult(result);
          addResultsToSession([result]);
        }
        if (lastResult || allResults.length) showResults();
      })
      .catch(error => {
        uploadSection.classList.remove('loading');
        if (allResults.length) showResults();
        console.error('Error:', error);
        setStatus('Failed: ' + error.message + ' — Is the server running? Start it with: python server.py  (then open http://127.0.0.1:5000/)');
        alert('Upload failed: ' + error.message + '\n\nMake sure the server is running (python server.py) and the page is open at http://127.0.0.1:5000/');
      });
  }

  // File picker change
  fileInput.addEventListener('change', function() { extractFiles(fileInput.files); fileInput.value = ''; });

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
