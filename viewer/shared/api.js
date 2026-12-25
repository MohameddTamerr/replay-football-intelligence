/* The one client both interfaces use.

   Two ways to answer, one shape of answer:
   - the local server (python -m replay serve) on this machine or at the address
     set in viewer/shared/config.js;
   - this browser, through viewer/shared/local-api.js, when no server answers.
     That is what a published copy does: teams, preferences, sessions, notes and
     coach verdicts live in local storage and the bundled match's analysis is read
     from the pipeline's own JSON. Uploading, tracking and headset sending need
     the pipeline and say so instead of failing.

   The switch happens once, on the first request that cannot reach a server, and
   every later call goes the same way, so a screen never half-works. */
(function () {
  const base = () => String(window.ReplayConfig?.apiBase || '').replace(/\/+$/, '');
  let mode = 'unknown';

  class ApiError extends Error {
    constructor(status, body) {
      super(body?.error?.message || (status ? `The server answered ${status}.` : 'The RE:PLAY server is not answering.'));
      this.status = status;
      this.code = body?.error?.code || (status ? 'http' : 'offline');
      this.body = body;
    }
  }

  /* the browser's own copy, used when no server answers */
  function locally(method, path, body) {
    const local = window.ReplayLocal;
    if (!local) throw new ApiError(0, null);
    return local.answer(method, path, body).catch(error => {
      if (error instanceof ApiError) throw error;
      if (error?.body) throw new ApiError(error.status || 0, error.body);
      throw error;
    });
  }

  async function request(method, path, body, options = {}) {
    if (mode === 'browser') return locally(method, path, body);
    let response;
    try {
      response = await fetch(`${base()}/api${path}`, {
        method,
        headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
        ...options,
      });
    } catch (error) {
      if (error.name === 'AbortError') throw error;
      /* Nothing has answered yet: this page is the published copy. Once a server
         has answered, a failed request is an outage, not a different source of
         truth - switching there would answer from browser storage and drop the
         session the server still holds. */
      if (window.ReplayLocal && mode === 'unknown') { mode = 'browser'; return locally(method, path, body); }
      throw new ApiError(0, null);
    }
    /* A static host answers /api/... with its own page, not JSON. That is not a
       server: from here on this page is the published copy. */
    const data = await response.json().catch(() => null);
    if (data === null) {
      if (window.ReplayLocal && mode === 'unknown') { mode = 'browser'; return locally(method, path, body); }
      throw new ApiError(response.status, null);
    }
    if (!response.ok) throw new ApiError(response.status, data);
    if (mode === 'unknown') mode = 'server';
    return data;
  }

  /* XHR because fetch cannot report how much of a file has been sent */
  function upload(file, fields, onProgress) {
    if (mode === 'browser') {
      const message = window.ReplayLocal?.uploadMessage || 'Uploading a match needs the RE:PLAY server.';
      const refused = Promise.reject(new ApiError(0, { error: { code: 'unsupported', message } }));
      refused.catch(() => {});
      return { done: refused, cancel() {} };
    }
    const query = new URLSearchParams({ filename: file.name });
    for (const [key, value] of Object.entries(fields)) if (value) query.set(key, value);
    const xhr = new XMLHttpRequest();
    const done = new Promise((resolve, reject) => {
      xhr.open('POST', `${base()}/api/matches?${query}`);
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
      xhr.upload.onprogress = event => event.lengthComputable && onProgress?.(event.loaded / event.total);
      xhr.onload = () => {
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch { /* reported by status */ }
        if (xhr.status === 201) resolve(body); else reject(new ApiError(xhr.status, body));
      };
      xhr.onerror = () => reject(new ApiError(0, null));
      xhr.onabort = () => reject(Object.assign(new Error('Upload cancelled.'), { code: 'cancelled' }));
      xhr.send(file);
    });
    return { done, cancel: () => xhr.abort() };
  }

  const seconds = ms => `${(ms / 1000).toFixed(2)} s`;
  const when = iso => {
    if (!iso) return '';
    const days = Math.floor((new Date().setHours(0, 0, 0, 0) - new Date(iso).setHours(0, 0, 0, 0)) / 86400000);
    const clock = new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    return days <= 0 ? `today ${clock}` : days === 1 ? `yesterday ${clock}` : days < 7 ? `${days} days ago` : new Date(iso).toLocaleDateString();
  };
  const words = value => String(value ?? '').toLowerCase().replaceAll('_', ' ');
  const sentence = value => { const text = words(value); return text.charAt(0).toUpperCase() + text.slice(1); };
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);

  /* what a match status means, in the same words everywhere */
  const STATUS = {
    ready: { label: 'Ready', tone: 'green' }, processing: { label: 'Processing', tone: 'yellow' },
    queued: { label: 'Queued', tone: 'blue' }, video_only: { label: 'Video only', tone: 'yellow' },
    failed: { label: 'Failed', tone: 'red' }, cancelled: { label: 'Cancelled', tone: 'red' },
  };
  const statusDetail = match => {
    const job = match.job;
    if (!job) return match.origin === 'bundled' ? 'Bundled pipeline run' : '';
    const step = job.steps.find(item => item.status === 'running');
    if (step) return `Step ${job.progress.finished_steps + 1} of ${job.progress.total_steps}: ${step.title.toLowerCase()}`;
    if (match.status === 'failed') return job.error;
    if (match.status === 'video_only') return 'Ready to watch. Player tracking has not been run.';
    return '';
  };

  window.ReplayApi = {
    ApiError, upload, seconds, when, words, sentence, escape, STATUS, statusDetail,
    /* 'server', 'browser', or 'unknown' before the first answer */
    get mode() { return mode; },
    get serverBase() { return base(); },
    get: (path, options) => request('GET', path, undefined, options),
    post: (path, body = {}) => request('POST', path, body),
    put: (path, body) => request('PUT', path, body),
    patch: (path, body, options) => request('PATCH', path, body, options),
    remove: path => request('DELETE', path),
  };
})();
