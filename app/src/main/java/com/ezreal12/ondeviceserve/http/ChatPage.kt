package com.ezreal12.ondeviceserve.http

/**
 * LAN 브라우저용 웹 채팅 페이지(F9).
 *
 * 범위(D-07):
 * - 이 페이지는 `/health` 로 상태·활성 모델을 읽고 `/v1/chat/completions` 로 대화 1건을 보낸다.
 * - 모델 교체·다운로드·삭제·설정 변경 경로(관리·admin)는 페이지에 없다.
 *
 * 보안:
 * - API 키는 input 에서 읽어 **메모리 변수에만** 둔다. localStorage/sessionStorage/cookie 를 쓰지 않는다.
 * - `?key=&q=` 로 진입하면 1회 자동 전송하고, 키가 주소창·방문 기록·Referer 에 남지 않도록
 *   `history.replaceState` 로 쿼리를 즉시 지운다.
 * - 모델 출력은 `textContent` 로만 넣는다(innerHTML 미사용).
 *
 * 요청 형식:
 * - `model` 은 `/health` 가 돌려준 값과 **완전히 같아야** 한다([ChatHandler] 가
 *   `activeModelId() != request.model` 이면 404 model_not_found 로 거절한다).
 */
internal object ChatPage {

    /** 페이지 전체 바이트(UTF-8). Content-Length 계산에 쓴다. */
    fun bytes(): ByteArray = HTML.toByteArray(Charsets.UTF_8)

    fun html(): String = HTML

    private val HTML = """
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>On-Device Chat</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; }
  body { display: flex; flex-direction: column; background: #0f1115; color: #e6e8ee;
         font: 15px/1.5 -apple-system, "Segoe UI", Roboto, "Noto Sans KR", sans-serif; }
  header { flex: 0 0 auto; padding: 10px 12px 8px; border-bottom: 1px solid #23262e; }
  h1 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: .2px; }
  .health { margin-top: 4px; font-size: 12px; color: #9aa0ad; word-break: break-all; }
  .health.ok { color: #58c98a; }
  .health.bad { color: #e0645c; }
  main { flex: 1 1 auto; overflow-y: auto; padding: 12px; -webkit-overflow-scrolling: touch; }
  .msg { margin: 0 0 12px; padding: 9px 11px; border-radius: 10px; max-width: 92%; }
  .msg.user { margin-left: auto; background: #1d3a5f; }
  .msg.assistant { background: #1a1d24; border: 1px solid #262a33; }
  .who { display: block; font-size: 11px; color: #8b93a3; margin-bottom: 3px; }
  .msg pre { margin: 0; white-space: pre-wrap; word-break: break-word; font: inherit; }
  form { flex: 0 0 auto; padding: 8px 12px calc(8px + env(safe-area-inset-bottom));
         border-top: 1px solid #23262e; display: grid; gap: 6px;
         grid-template-columns: 1fr auto; }
  #key { grid-column: 1 / -1; }
  input { padding: 10px; border-radius: 8px; border: 1px solid #2c303a; background: #14171d;
          color: inherit; font: inherit; min-width: 0; }
  button { padding: 10px 16px; border-radius: 8px; border: 0; background: #3b7ddd;
           color: #fff; font: inherit; font-weight: 600; }
  button[disabled] { opacity: .55; }
  #status { flex: 0 0 auto; padding: 0 12px 8px; font-size: 12px; color: #9aa0ad; min-height: 16px; }
</style>
</head>
<body>
<header>
  <h1>On-Device Chat</h1>
  <div id="health" class="health">health: 확인 중</div>
</header>
<main id="log" aria-live="polite"></main>
<form id="form">
  <input id="key" type="password" placeholder="API 키 (이 탭 메모리에만 보관)" autocomplete="off" autocapitalize="off" spellcheck="false">
  <input id="q" type="text" placeholder="메시지" autocomplete="off">
  <button id="send" type="submit">전송</button>
</form>
<div id="status"></div>
<script>
(function () {
  'use strict';

  var KEY = '';
  var MODEL = null;
  var busy = false;

  var logEl = document.getElementById('log');
  var healthEl = document.getElementById('health');
  var statusEl = document.getElementById('status');
  var keyEl = document.getElementById('key');
  var qEl = document.getElementById('q');
  var formEl = document.getElementById('form');
  var sendEl = document.getElementById('send');

  function setStatus(t) { statusEl.textContent = t || ''; }

  function setHealth(t, ok) {
    healthEl.textContent = t;
    healthEl.className = 'health ' + (ok ? 'ok' : 'bad');
  }

  function addMsg(role, text) {
    var wrap = document.createElement('div');
    wrap.className = 'msg ' + role;
    var who = document.createElement('span');
    who.className = 'who';
    who.textContent = role === 'user' ? '나' : '모델';
    var body = document.createElement('pre');
    body.textContent = text || '';
    wrap.appendChild(who);
    wrap.appendChild(body);
    logEl.appendChild(wrap);
    logEl.scrollTop = logEl.scrollHeight;
    return body;
  }

  function readHealth() {
    return fetch('/health', { cache: 'no-store' }).then(function (r) {
      if (!r.ok) { throw new Error('health 요청 실패 (HTTP ' + r.status + ')'); }
      return r.json();
    });
  }

  function checkHealth() {
    return readHealth().then(function (h) {
      MODEL = h.model || null;
      setHealth('health: ' + h.status + ' · ' + (MODEL || '(모델 없음)'), h.status === 'ok');
      return h;
    }).catch(function (e) {
      MODEL = null;
      setHealth('health: ' + (e && e.message ? e.message : '연결 실패'), false);
      throw e;
    });
  }

  function send(text) {
    var prompt = (text || '').trim();
    if (!prompt || busy) { return; }
    if (!KEY) { setStatus('API 키를 먼저 입력하세요.'); keyEl.focus(); return; }

    busy = true;
    sendEl.disabled = true;
    setStatus('응답 대기 중');
    addMsg('user', prompt);
    var out = addMsg('assistant', '');
    var started = Date.now();

    checkHealth().catch(function () {
      throw new Error('서버 /health 가 응답하지 않습니다');
    }).then(function () {
      if (!MODEL) { throw new Error('활성 모델이 없습니다 (앱에서 모델을 활성화해야 합니다)'); }
      return fetch('/v1/chat/completions', {
        method: 'POST',
        cache: 'no-store',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': 'Bearer ' + KEY
        },
        body: JSON.stringify({
          model: MODEL,
          messages: [{ role: 'user', content: prompt }],
          stream: false
        })
      });
    }).then(function (r) {
      return r.text().then(function (t) {
        return { ok: r.ok, status: r.status, text: t };
      });
    }).then(function (x) {
      var body = null;
      try { body = JSON.parse(x.text); } catch (ignored) { body = null; }
      if (!x.ok) {
        var err = body && body.error ? body.error : null;
        var msg = err && err.message ? err.message : (x.text || '');
        var code = err && err.code ? ' [' + err.code + ']' : '';
        out.textContent = msg + code;
        throw new Error('HTTP ' + x.status + code);
      }
      var choice = body && body.choices ? body.choices[0] : null;
      var content = choice && choice.message ? choice.message.content : null;
      out.textContent = content || '(빈 응답)';
      var usage = (body && body.usage) || {};
      var secs = ((Date.now() - started) / 1000).toFixed(1);
      setStatus('완료 ' + secs + '초 · total_tokens ' +
        (usage.total_tokens != null ? usage.total_tokens : '?'));
    }).catch(function (e) {
      if (!out.textContent) { out.textContent = '(응답 없음)'; }
      setStatus('실패: ' + (e && e.message ? e.message : e));
    }).then(function () {
      busy = false;
      sendEl.disabled = false;
      qEl.focus();
    });
  }

  keyEl.addEventListener('input', function () { KEY = keyEl.value.trim(); });

  formEl.addEventListener('submit', function (e) {
    e.preventDefault();
    var value = qEl.value;
    qEl.value = '';
    send(value);
  });

  checkHealth().catch(function () {});
  window.setInterval(function () { checkHealth().catch(function () {}); }, 15000);

  var params = new URLSearchParams(window.location.search);
  var urlKey = (params.get('key') || '').trim();
  var urlQuery = params.get('q') || '';
  if (urlKey) { KEY = urlKey; keyEl.value = urlKey; }
  if (urlKey || urlQuery) {
    // 키를 주소창·방문 기록·Referer 에 남기지 않는다.
    if (window.history && window.history.replaceState) {
      window.history.replaceState(null, '', window.location.pathname);
    }
  }
  if (urlQuery) {
    if (KEY) {
      send(urlQuery);
    } else {
      qEl.value = urlQuery;
      setStatus('?q= 자동 전송에는 ?key= 도 필요합니다.');
    }
  }
})();
</script>
</body>
</html>
""".trimIndent()
}
