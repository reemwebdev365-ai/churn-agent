const form = document.getElementById('chatForm');
const input = document.getElementById('messageInput');
const messages = document.getElementById('messages');
const sendBtn = document.getElementById('sendBtn');
const welcome = document.getElementById('welcomeState');
const toast = document.getElementById('toast');
let currentChatId = null;

function showToast(text) {
  toast.textContent = text;
  toast.classList.add('show');
  window.setTimeout(() => toast.classList.remove('show'), 2200);
}
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}
function addMessage(role, text, sources = []) {
  if (welcome) welcome.remove();
  const row = document.createElement('div');
  row.className = `message-row ${role}`;
  const avatar = role === 'user' ? '●' : '▣';
  const sourceHtml = sources.length ? `<details class="sources"><summary>▤ &nbsp;Sources: ${sources.length} document(s) ⌄</summary><ul>${sources.map(s => `<li>${escapeHtml(s)}</li>`).join('')}</ul></details>` : '';
  row.innerHTML = `<div class="avatar" aria-hidden="true">${avatar}</div><div class="bubble-wrap"><div class="bubble message-text" dir="auto">${escapeHtml(text)}</div>${sourceHtml}<div class="message-time">${new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'})}</div></div>`;
  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || sendBtn.disabled) return;
  addMessage('user', message);
  input.value = '';
  input.style.height = 'auto';
  sendBtn.disabled = true;
  sendBtn.innerHTML = '<span style="color:white;font-size:22px">…</span>';
  const pending = document.createElement('div');
  pending.className = 'message-row assistant';
  pending.id = 'pendingReply';
  pending.innerHTML = '<div class="avatar">▣</div><div class="bubble-wrap"><div class="bubble" dir="auto">جاري تحليل الطلب وتشغيل الـ Agent…</div></div>';
  messages.appendChild(pending);
  messages.scrollTop = messages.scrollHeight;
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message, chat_id: currentChatId})
    });
    const data = await response.json();
    pending.remove();
    if (!response.ok) throw new Error(data.error || 'حدث خطأ أثناء إرسال الرسالة.');
    if (data.chat_id) currentChatId = data.chat_id;
    addMessage('assistant', data.answer, data.sources || []);
  } catch (error) {
    pending.remove();
    addMessage('assistant', error.message || 'تعذر الاتصال بالخادم.');
  } finally {
    sendBtn.disabled = false;
    sendBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M3 11.5 21 3l-6.8 18-3.1-7.1L3 11.5Z"/><path d="m11.1 13.9 4.6-4.6"/></svg>';
    input.focus();
  }
});

input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
});
input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.getElementById('newChatBtn').addEventListener('click', async () => {
  try {
    const response = await fetch('/api/new-chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({chat_id: currentChatId})
    });
    if (!response.ok) throw new Error();
    const newData = await response.json();
    currentChatId = newData.chat_id || null;
    messages.innerHTML = '<div class="welcome-state" id="welcomeState"><div class="welcome-bubble">✦</div><h3>Welcome to your Retention Assistant</h3><p>Ask about churn risk, eligible offers, or customer retention policies.</p></div>';
    showToast('بدأت محادثة جديدة');
  } catch { showToast('تعذر بدء محادثة جديدة'); }
});
document.getElementById('historyBtn').addEventListener('click', () => showToast('سجل المحادثات غير مفعّل في النسخة الحالية'));
document.getElementById('aboutBtn').addEventListener('click', () => showToast('Customer Churn Retention Agent · LangGraph · ML · RAG'));