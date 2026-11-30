// Executed by node inside the isolated Outpost container. No caller selects a URL.
import { existsSync } from 'node:fs';

const limit = 4 * 1024 * 1024;
class Refused extends Error {
  constructor(code, message, details) {
    super(message);
    this.code = code;
    this.details = details;
  }
}
function requireValue(valid) {
  if (!valid) throw new Refused('invalid_request', 'Invalid recorder operation or fields.');
}
function fields(payload, required = [], optional = []) {
  requireValue(payload && typeof payload === 'object' && !Array.isArray(payload));
  requireValue(required.every(key => Object.hasOwn(payload, key)));
  requireValue(Object.keys(payload).every(key => [...required, ...optional].includes(key)));
}
function identifier(value) {
  requireValue(typeof value === 'string' && /^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$/.test(value));
  return value;
}
function text(value, max) {
  requireValue(typeof value === 'string' && value.trim() && value.length <= max);
  return value;
}
async function call(path, method = 'GET', body) {
  const multipart = body instanceof FormData;
  const headers = { 'X-Outpost-Request': '1' };
  if (body !== undefined && !multipart) headers['Content-Type'] = 'application/json';
  const response = await fetch('http://127.0.0.1:8080' + path, {
    method, headers, body: multipart ? body : JSON.stringify(body),
    redirect: 'error', signal: AbortSignal.timeout(path === '/api/answers/test' ? 120000 : 30000),
  });
  const chunks = [];
  let size = 0;
  for await (const chunk of response.body) {
    size += chunk.byteLength;
    if (size > limit) throw new Refused('response_limit', 'The isolated Outpost response exceeded 4 MiB.');
    chunks.push(chunk);
  }
  const value = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  if (!response.ok) throw new Refused(value?.error?.code || 'outpost_http',
    value?.error?.message || ('Outpost returned HTTP ' + response.status), value?.error?.details);
  return value;
}
async function dispatch(operation, p) {
  const conv = '/api/chat/conversations';
  const reads = new Map([['health','/api/health'], ['settings','/api/settings'], ['chat_status','/api/chat/status'],
    ['models','/api/chat/models'], ['test','/api/answers/test']]);
  if (reads.has(operation)) {
    fields(p);
    return call(reads.get(operation), operation === 'test' ? 'POST' : 'GET');
  }
  switch (operation) {
    case 'boundary':
      fields(p);
      return { private_paths_absent: !existsSync('/exchange/model.sock') && !existsSync('/run/recorder/control.sock') };
    case 'configure': {
      fields(p, ['tools']);
      requireValue(typeof p.tools === 'boolean');
      const session = identifier(process.env.RECORDER_SESSION);
      return call('/api/settings', 'PATCH', { 'answers.enabled': true,
        'answers.endpoint': 'http://127.0.0.1:11435/capture/' + session + '/v1',
        'answers.model': text(process.env.RECORDER_MODEL, 250), 'tools.enabled': p.tools,
        'search.semantic.enabled': false, 'ocr.auto': false });
    }
    case 'create': {
      fields(p, ['use_library'], ['document_id']);
      requireValue(typeof p.use_library === 'boolean');
      const body = { useLibrary: p.use_library, model: text(process.env.RECORDER_MODEL, 250) };
      if (Object.hasOwn(p, 'document_id')) body.about = { kind:'document', id:identifier(p.document_id) };
      return call(conv, 'POST', body);
    }
    case 'set_library':
      fields(p, ['conversation_id', 'use_library']);
      requireValue(typeof p.use_library === 'boolean');
      return call(conv + '/' + identifier(p.conversation_id), 'PATCH', {useLibrary:p.use_library});
    case 'read':
    case 'stop':
      fields(p, ['conversation_id']);
      return call(conv + '/' + identifier(p.conversation_id) + (operation === 'stop' ? '/stop' : ''),
        operation === 'stop' ? 'POST' : 'GET');
    case 'send':
      fields(p, ['conversation_id', 'text']);
      return call(conv + '/' + identifier(p.conversation_id) + '/messages', 'POST', {text:text(p.text, 16000)});
    case 'import': {
      fields(p, ['name','text']);
      requireValue(typeof p.name === 'string' && /^[A-Za-z0-9][A-Za-z0-9._ -]{0,160}\.(txt|md|markdown)$/i.test(p.name));
      const form = new FormData();
      form.append('file', new Blob([text(p.text, 1024*1024)], {type:'text/plain;charset=utf-8'}), p.name);
      return call('/api/documents', 'POST', form);
    }
    case 'document':
    case 'document_text':
      fields(p, ['document_id']);
      return call('/api/documents/' + identifier(p.document_id) + (operation === 'document_text' ? '/text' : ''));
    default:
      throw new Refused('invalid_request', 'Unknown isolated Outpost operation.');
  }
}
try {
  let size = 0;
  const chunks = [];
  for await (const chunk of process.stdin) {
    size += chunk.length;
    requireValue(size <= limit);
    chunks.push(chunk);
  }
  const message = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  fields(message, ['operation','payload']);
  const result = JSON.stringify(await dispatch(message.operation, message.payload));
  requireValue(Buffer.byteLength(result) <= limit);
  process.stdout.write(result);
} catch (error) {
  process.stdout.write(JSON.stringify({error:{code:error.code || 'outpost_control',
    message:String(error.message).slice(0,500), details:error.details}}));
  process.exitCode = 1;
}
