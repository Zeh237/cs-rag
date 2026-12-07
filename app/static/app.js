
const API_BASE = '';
let authToken = localStorage.getItem('csc_token') || null;
let currentUser = JSON.parse(localStorage.getItem('csc_user') || 'null');
let activeChatId = null;
let capabilities = null;


function authHeaders() {
    return { 'Content-Type': 'application/json', 'Authorization': `Bearer ${authToken}` };
}

function saveSession(token, user) {
    authToken = token;
    currentUser = user;
    localStorage.setItem('csc_token', token);
    localStorage.setItem('csc_user', JSON.stringify(user));
}

function clearSession() {
    authToken = null;
    currentUser = null;
    activeChatId = null;
    localStorage.removeItem('csc_token');
    localStorage.removeItem('csc_user');
    localStorage.removeItem('csc_active_chat');
}


const authOverlay  = document.getElementById('authOverlay');
const appShell     = document.getElementById('appShell');
const loginPanel   = document.getElementById('loginPanel');
const signupPanel  = document.getElementById('signupPanel');
const loginForm    = document.getElementById('loginForm');
const signupForm   = document.getElementById('signupForm');
const loginError   = document.getElementById('loginError');
const signupError  = document.getElementById('signupError');
const goToSignup   = document.getElementById('goToSignup');
const goToLogin    = document.getElementById('goToLogin');
const logoutBtn    = document.getElementById('logoutBtn');
const userPillName = document.getElementById('userPillName');

function showAuthPanel(panel) {
    loginPanel.classList.add('hidden');
    signupPanel.classList.add('hidden');
    loginError.classList.add('hidden');
    signupError.classList.add('hidden');
    loginError.textContent = '';
    signupError.textContent = '';
    panel.classList.remove('hidden');
}

function showApp() {
    authOverlay.classList.add('hidden');
    appShell.classList.remove('hidden');
    if (currentUser) userPillName.textContent = currentUser.username;
    checkHealth();
    loadChatList();
}

function showAuthOverlay() {
    authOverlay.classList.remove('hidden');
    appShell.classList.add('hidden');
    showAuthPanel(loginPanel);
}

function setAuthBtnLoading(btn, loading) {
    const label   = btn.querySelector('.auth-btn-label');
    const spinner = btn.querySelector('.auth-btn-spinner');
    btn.disabled = loading;
    label.classList.toggle('hidden', loading);
    spinner.classList.toggle('hidden', !loading);
}

function showFormError(el, msg) {
    el.textContent = msg;
    el.classList.remove('hidden');
}


goToSignup?.addEventListener('click', () => showAuthPanel(signupPanel));
goToLogin?.addEventListener('click',  () => showAuthPanel(loginPanel));


loginForm?.addEventListener('submit', async (e) => {
    e.preventDefault();
    loginError.classList.add('hidden');
    const btn = document.getElementById('loginBtn');
    const username = document.getElementById('loginUsername').value.trim();
    const password = document.getElementById('loginPassword').value;
    if (!username || !password) { showFormError(loginError, 'Please fill in all fields.'); return; }
    setAuthBtnLoading(btn, true);
    try {
        const res = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password }),
        });
        const data = await res.json();
        if (!res.ok) { showFormError(loginError, data.detail || 'Login failed'); return; }

        const meRes = await fetch(`${API_BASE}/auth/me`, {
            headers: { 'Authorization': `Bearer ${data.access_token}` }
        });
        const user = await meRes.json();
        saveSession(data.access_token, user);
        showApp();
    } catch (err) {
        showFormError(loginError, 'Network error. Please try again.');
    } finally {
        setAuthBtnLoading(btn, false);
    }
});


signupForm?.addEventListener('submit', async (e) => {
    e.preventDefault();
    signupError.classList.add('hidden');
    const btn = document.getElementById('signupBtn');
    const username = document.getElementById('signupUsername').value.trim();
    const password = document.getElementById('signupPassword').value;
    if (!username || !password) { showFormError(signupError, 'Please fill in all fields.'); return; }
    if (password.length < 6) { showFormError(signupError, 'Password must be at least 6 characters.'); return; }
    setAuthBtnLoading(btn, true);
    try {
        const res = await fetch(`${API_BASE}/auth/register`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password }),
        });
        const data = await res.json();
        if (!res.ok) { showFormError(signupError, data.detail || 'Registration failed'); return; }

        const loginRes = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password }),
        });
        const loginData = await loginRes.json();
        saveSession(loginData.access_token, data);
        showApp();
    } catch (err) {
        showFormError(signupError, 'Network error. Please try again.');
    } finally {
        setAuthBtnLoading(btn, false);
    }
});


logoutBtn?.addEventListener('click', () => {
    closeMenus();
    clearSession();
    activeChatId = null;
    showAuthOverlay();
});


document.querySelectorAll('.auth-eye-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const input = document.getElementById(btn.dataset.target);
        const isPassword = input.type === 'password';
        input.type = isPassword ? 'text' : 'password';
        btn.querySelector('.eye-icon').classList.toggle('hidden', isPassword);
        btn.querySelector('.eye-off-icon').classList.toggle('hidden', !isPassword);
    });
});


if (authToken && currentUser) {
    showApp();
} else {
    showAuthOverlay();
}


const menuBtn         = document.getElementById('menuBtn');
const menuDropdown    = document.getElementById('menuDropdown');
const chatMenuBtn     = document.getElementById('chatMenuBtn');
const chatMenuDropdown = document.getElementById('chatMenuDropdown');

function setMenuOpen(btn, dropdown, open) {
    if (!btn || !dropdown) return;
    dropdown.classList.toggle('hidden', !open);
    btn.setAttribute('aria-expanded', String(open));
}

function closeMenus() {
    setMenuOpen(menuBtn, menuDropdown, false);
    setMenuOpen(chatMenuBtn, chatMenuDropdown, false);
}

function toggleMenu(btn, dropdown) {
    const willOpen = dropdown?.classList.contains('hidden');
    closeMenus();
    if (willOpen) setMenuOpen(btn, dropdown, true);
}

menuBtn?.addEventListener('click', (e) => { e.stopPropagation(); toggleMenu(menuBtn, menuDropdown); });
chatMenuBtn?.addEventListener('click', (e) => { e.stopPropagation(); toggleMenu(chatMenuBtn, chatMenuDropdown); });
document.addEventListener('click', (e) => { if (!e.target.closest('.menu-wrap')) closeMenus(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeMenus(); });


const tabBtns     = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');

function showTab(tabName) {
    tabBtns.forEach(btn => btn.classList.toggle('active', btn.dataset.tab === tabName));
    tabContents.forEach(content => content.classList.toggle('active', content.id === `${tabName}-tab`));
    closeMenus();
}
tabBtns.forEach(btn => btn.addEventListener('click', () => showTab(btn.dataset.tab)));


async function checkHealth() {
    const indicator = document.getElementById('healthIndicator');
    if (!indicator) return;
    try {
        const res  = await fetch(`${API_BASE}/health`);
        const data = await res.json();
        capabilities = data;
        const ok   = data.status === 'ok' && data.elasticsearch;
        indicator.querySelector('.dot').style.background = ok ? '#0a0a0a' : '#b42318';
        indicator.querySelector('span:last-child').textContent = ok ? 'Connected' : 'Disconnected';
        updateModeBar();
    } catch {
        indicator.querySelector('.dot').style.background = '#b42318';
        indicator.querySelector('span:last-child').textContent = 'Offline';
    }
}

function updateModeBar() {
    const modelSelect   = document.getElementById('chatModelSelect');
    const savedModel    = localStorage.getItem('csc_chat_model') || 'default';

    if (modelSelect) {
        const defaultName = capabilities?.llm_model || 'local';
        const options = [
            `<option value="default">Default (${escapeHtml(defaultName)})</option>`,
        ];
        if (capabilities?.judge_model) {
            const disabledAttr = capabilities.judge_enabled ? '' : ' disabled';
            const suffix = capabilities.judge_enabled ? '' : ' (no API key)';
            options.push(
                `<option value="judge"${disabledAttr}>Judge: ${escapeHtml(capabilities.judge_model)}${suffix}</option>`
            );
        }
        modelSelect.innerHTML = options.join('');
        if (savedModel === 'judge' && capabilities?.judge_enabled) {
            modelSelect.value = 'judge';
        } else {
            modelSelect.value = 'default';
        }
    }
    updateModeBarAvailability();
}

function updateModeBarAvailability() {
    const researchLabel = document.getElementById('researchModeLabel');
    const hintEl        = document.getElementById('chatModeHint');
    const researchRadio = researchLabel?.querySelector('input[value="research"]');
    const modelSelect   = document.getElementById('chatModelSelect');
    const selectedModel = modelSelect?.value || 'default';
    const usingJudge    = selectedModel === 'judge' && capabilities?.judge_enabled;
    const researchOk    = Boolean(capabilities?.vision_enabled || usingJudge);

    if (researchOk) {
        researchLabel?.classList.remove('disabled');
        if (researchRadio) researchRadio.disabled = false;
        const activeVision = usingJudge ? capabilities.judge_model : (capabilities?.vision_model || 'vision model');
        researchLabel?.setAttribute('title', `Research: deep-dives a document using ${activeVision}`);
    } else {
        researchLabel?.classList.add('disabled');
        researchLabel?.setAttribute('title', 'Research mode requires a vision model — not configured');
        if (researchRadio) {
            researchRadio.disabled = true;
            if (researchRadio.checked) {
                const autoRadio = document.querySelector('input[name="answerMode"][value="auto"]');
                if (autoRadio) autoRadio.checked = true;
            }
        }
    }

    if (hintEl) {
        if (usingJudge) {
            hintEl.textContent = `Model: ${capabilities.judge_model}`;
        } else if (capabilities?.vision_enabled) {
            hintEl.textContent = `Vision: ${capabilities.vision_model || 'on'} · LLM: ${capabilities.llm_model || 'n/a'}`;
        } else {
            hintEl.textContent = capabilities?.llm_model ? `LLM: ${capabilities.llm_model}` : '';
        }
    }
}

document.getElementById('chatModelSelect')?.addEventListener('change', (e) => {
    localStorage.setItem('csc_chat_model', e.target.value);
    updateModeBarAvailability();
});


const chatLayout      = document.getElementById('chatLayout');
const sidebarCloseBtn = document.getElementById('sidebarCloseBtn');
const sidebarOpenBtn  = document.getElementById('sidebarOpenBtn');
const chatListEl      = document.getElementById('chatList');

function setSidebarCollapsed(collapsed) {
    if (!chatLayout) return;
    chatLayout.classList.toggle('sidebar-collapsed', collapsed);
    localStorage.setItem('csc_sidebar_collapsed', collapsed ? '1' : '0');
}

if (localStorage.getItem('csc_sidebar_collapsed') === '1') {
    setSidebarCollapsed(true);
}
sidebarCloseBtn?.addEventListener('click', () => setSidebarCollapsed(true));
sidebarOpenBtn?.addEventListener('click', () => setSidebarCollapsed(false));
const newChatModal    = document.getElementById('newChatModal');
const newChatTitleEl  = document.getElementById('newChatTitle');
const chatNoSelection = document.getElementById('chatNoSelection');
const chatActive      = document.getElementById('chatActive');
const chatTitleLabel  = document.getElementById('chatTitleLabel');
const chatMessages    = document.getElementById('chatMessages');
const chatWelcome     = document.getElementById('chatWelcome');

let chatListData = [];

async function loadChatList() {
    if (!authToken) return;
    try {
        const res   = await fetch(`${API_BASE}/chats`, { headers: authHeaders() });
        if (res.status === 401) { clearSession(); showAuthOverlay(); return; }
        chatListData = await res.json();
        renderChatList();
        const storedChatId = Number(localStorage.getItem('csc_active_chat'));
        if (storedChatId && chatListData.some(c => c.id === storedChatId)) {
            selectChat(storedChatId);
        } else {
            activeChatId = null;
            localStorage.removeItem('csc_active_chat');
            chatNoSelection?.classList.remove('hidden');
            chatActive?.classList.add('hidden');
            renderChatList();
        }
    } catch (e) {
        console.error('Failed to load chats', e);
    }
}

function renderChatList() {
    if (!chatListEl) return;
    if (chatListData.length === 0) {
        chatListEl.innerHTML = '<p class="chat-list-empty">No chats yet.<br>Click + to start one.</p>';
        return;
    }
    chatListEl.innerHTML = chatListData.map(c => `
        <div class="chat-list-item${c.id === activeChatId ? ' active' : ''}" data-id="${c.id}" id="chatItem-${c.id}">
            <span class="chat-list-item-name" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</span>
            <button class="chat-list-item-del" data-id="${c.id}" title="Delete chat" aria-label="Delete chat">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
            </button>
        </div>
    `).join('');
    chatListEl.querySelectorAll('.chat-list-item').forEach(item => {
        item.addEventListener('click', (e) => {
            if (e.target.closest('.chat-list-item-del')) return;
            selectChat(Number(item.dataset.id));
        });
    });
    chatListEl.querySelectorAll('.chat-list-item-del').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            openDeleteChatModal(Number(btn.dataset.id));
        });
    });
}

function selectChat(chatId) {
    const chat = chatListData.find(c => c.id === chatId);
    if (!chat) return;
    activeChatId = chatId;
    localStorage.setItem('csc_active_chat', String(chatId));
    renderChatList();
    chatNoSelection?.classList.add('hidden');
    chatActive?.classList.remove('hidden');
    if (chatTitleLabel) chatTitleLabel.textContent = chat.title;

    if (chatMessages) {
        chatMessages.innerHTML = '';
        const welcome = document.createElement('div');
        welcome.className = 'chat-welcome';
        welcome.id = 'chatWelcome';
        welcome.innerHTML = `
            <div class="welcome-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">
                    <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/>
                    <polyline points="3.27 6.96 12 12.01 20.73 6.96"/>
                    <line x1="12" y1="22.08" x2="12" y2="12"/>
                </svg>
            </div>
            <h1>How can I help with your CS notes?</h1>
            <p>Ask about algorithms, machine learning, theory of computation, and more.</p>`;
        chatMessages.appendChild(welcome);
    }

    loadChatHistory(chatId);
}

async function loadChatHistory(chatId) {
    try {
        const res  = await fetch(`${API_BASE}/chats/${chatId}`, { headers: authHeaders() });
        const data = await res.json();
        if (data.history && data.history.length > 0) {

            const welcome = chatMessages?.querySelector('.chat-welcome');
            if (welcome) welcome.remove();

            data.history.forEach(msg => {
                if (msg.role === 'user') {
                    addChatMessage('user', escapeHtml(msg.content).replace(/\n/g, '<br>'));
                } else {
                    const sources = Array.isArray(msg.sources) ? msg.sources : [];
                    const researchPaperId = sources.length && typeof sources[0].matching_score !== 'number' ? sources[0].paper_id : null;
                    const html = renderMarkdown(linkifyPageRefs(msg.content, researchPaperId));
                    const messageEl = addChatMessage('assistant', html);
                    if (messageEl && sources.length > 0) {
                        const sourcesEl = renderChatSources(sources);
                        if (sourcesEl) messageEl.appendChild(sourcesEl);
                    }
                }
            });
        }
    } catch (e) {
        console.error('Failed to load chat history', e);
    }
}


const deleteChatModal   = document.getElementById('deleteChatModal');
const deleteChatMessage = document.getElementById('deleteChatMessage');
const cancelDeleteChat  = document.getElementById('cancelDeleteChat');
const confirmDeleteChat = document.getElementById('confirmDeleteChat');
let pendingDeleteChatId = null;

function openDeleteChatModal(chatId) {
    const chat = chatListData.find(c => c.id === chatId);
    if (!chat) return;
    pendingDeleteChatId = chatId;
    if (deleteChatMessage) {
        deleteChatMessage.textContent = `Delete "${chat.title}"? This will clear all its history.`;
    }
    deleteChatModal?.classList.remove('hidden');
    setTimeout(() => cancelDeleteChat?.focus(), 50);
}

function closeDeleteChatModal() {
    deleteChatModal?.classList.add('hidden');
    pendingDeleteChatId = null;
}

async function deleteChat(chatId) {
    try {
        const res = await fetch(`${API_BASE}/chats/${chatId}`, { method: 'DELETE', headers: authHeaders() });
        if (res.status === 401) { clearSession(); showAuthOverlay(); return; }
        chatListData = chatListData.filter(c => c.id !== chatId);
        if (activeChatId === chatId) {
            activeChatId = null;
            localStorage.removeItem('csc_active_chat');
            chatNoSelection?.classList.remove('hidden');
            chatActive?.classList.add('hidden');
        }
        renderChatList();
    } catch (e) {
        console.error('Failed to delete chat', e);
    }
}

cancelDeleteChat?.addEventListener('click', closeDeleteChatModal);
deleteChatModal?.addEventListener('click', (e) => { if (e.target === deleteChatModal) closeDeleteChatModal(); });
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && deleteChatModal && !deleteChatModal.classList.contains('hidden')) {
        closeDeleteChatModal();
    }
});

confirmDeleteChat?.addEventListener('click', async () => {
    if (!pendingDeleteChatId) return;
    const chatId = pendingDeleteChatId;
    if (confirmDeleteChat) confirmDeleteChat.disabled = true;
    await deleteChat(chatId);
    if (confirmDeleteChat) confirmDeleteChat.disabled = false;
    closeDeleteChatModal();
});


function openNewChatModal() {
    if (newChatTitleEl) newChatTitleEl.value = '';
    newChatModal?.classList.remove('hidden');
    setTimeout(() => newChatTitleEl?.focus(), 50);
}

function closeNewChatModal() {
    newChatModal?.classList.add('hidden');
}

document.getElementById('newChatBtn')?.addEventListener('click', openNewChatModal);
document.getElementById('newChatBtnAlt')?.addEventListener('click', openNewChatModal);
document.getElementById('cancelNewChat')?.addEventListener('click', closeNewChatModal);
newChatModal?.addEventListener('click', (e) => { if (e.target === newChatModal) closeNewChatModal(); });
newChatTitleEl?.addEventListener('keydown', (e) => { if (e.key === 'Enter') document.getElementById('confirmNewChat')?.click(); });

document.getElementById('confirmNewChat')?.addEventListener('click', async () => {
    const title = newChatTitleEl?.value.trim() || 'New Chat';
    try {
        const res  = await fetch(`${API_BASE}/chats`, {
            method: 'POST',
            headers: authHeaders(),
            body: JSON.stringify({ title }),
        });
        if (res.status === 401) { clearSession(); showAuthOverlay(); return; }
        const newChat = await res.json();
        chatListData.unshift(newChat);
        closeNewChatModal();
        renderChatList();
        selectChat(newChat.id);
        showTab('query');
    } catch (e) {
        console.error('Failed to create chat', e);
    }
});


document.getElementById('deleteChatBtn')?.addEventListener('click', () => {
    closeMenus();
    if (!activeChatId) return;
    openDeleteChatModal(activeChatId);
});


const renameChatModal  = document.getElementById('renameChatModal');
const renameChatTitleEl = document.getElementById('renameChatTitle');

function openRenameChatModal() {
    const chat = chatListData.find(c => c.id === activeChatId);
    if (!chat) return;
    if (renameChatTitleEl) renameChatTitleEl.value = chat.title;
    renameChatModal?.classList.remove('hidden');
    setTimeout(() => renameChatTitleEl?.focus(), 50);
}

function closeRenameChatModal() {
    renameChatModal?.classList.add('hidden');
}

document.getElementById('renameChatBtn')?.addEventListener('click', () => {
    closeMenus();
    openRenameChatModal();
});
document.getElementById('cancelRenameChat')?.addEventListener('click', closeRenameChatModal);
renameChatModal?.addEventListener('click', (e) => { if (e.target === renameChatModal) closeRenameChatModal(); });
renameChatTitleEl?.addEventListener('keydown', (e) => { if (e.key === 'Enter') document.getElementById('confirmRenameChat')?.click(); });

document.getElementById('confirmRenameChat')?.addEventListener('click', async () => {
    if (!activeChatId) return;
    const newTitle = renameChatTitleEl?.value.trim();
    if (!newTitle) return;
    try {
        const res = await fetch(`${API_BASE}/chats/${activeChatId}`, {
            method: 'PATCH',
            headers: authHeaders(),
            body: JSON.stringify({ title: newTitle }),
        });
        if (!res.ok) { console.error('Rename failed'); return; }
        const updated = await res.json();
        const idx = chatListData.findIndex(c => c.id === activeChatId);
        if (idx >= 0) chatListData[idx].title = updated.title || newTitle;
        if (chatTitleLabel) chatTitleLabel.textContent = updated.title || newTitle;
        renderChatList();
        closeRenameChatModal();
    } catch (e) {
        console.error('Failed to rename chat', e);
    }
});


let selectedFile = null;
const dropZone     = document.getElementById('dropZone');
const fileInput    = document.getElementById('fileInput');
const fileList     = document.getElementById('fileList');
const ingestBtn    = document.getElementById('ingestBtn');
const ingestProgress = document.getElementById('ingestProgress');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const ingestResult = document.getElementById('ingestResult');

if (dropZone) {
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        handleFile(e.dataTransfer.files[0]);
    });
}
if (fileInput) fileInput.addEventListener('change', (e) => { handleFile(e.target.files[0]); fileInput.value = ''; });

function handleFile(file) {
    if (!file) return;
    const ok = ['.pdf', '.md', '.txt'].some(ext => file.name.toLowerCase().endsWith(ext));
    if (!ok) { showIngestResult('Only PDF, Markdown, or Text files are supported.', true); return; }
    selectedFile = file;
    renderFileItem(file);
    updateIngestButton();
}

function renderFileItem(file) {
    if (!fileList) return;
    const size = formatFileSize(file.size);
    fileList.innerHTML = `
        <div class="file-item">
            <div class="file-info">
                <div class="file-icon pdf">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                        <line x1="16" y1="13" x2="8" y2="13"/>
                        <line x1="16" y1="17" x2="8" y2="17"/>
                    </svg>
                </div>
                <div class="file-details">
                    <div class="file-name">${escapeHtml(file.name)}</div>
                    <div class="file-size">${size}</div>
                </div>
            </div>
            <button class="file-remove" id="removeFileBtn" aria-label="Remove file">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <line x1="18" y1="6" x2="6" y2="18"/>
                    <line x1="6" y1="6" x2="18" y2="18"/>
                </svg>
            </button>
        </div>
    `;
    document.getElementById('removeFileBtn').addEventListener('click', () => {
        selectedFile = null;
        fileList.innerHTML = '';
        updateIngestButton();
    });
}

function updateIngestButton() {
    if (!ingestBtn) return;
    const hasFile   = !!selectedFile;
    const titleVal  = document.getElementById('ingestTitle')?.value.trim();
    const authorsVal = document.getElementById('ingestAuthors')?.value.trim();
    const categoryVal = document.getElementById('ingestCategory')?.value.trim();
    ingestBtn.disabled = !(hasFile && titleVal && authorsVal && categoryVal);
}

['ingestTitle', 'ingestAuthors', 'ingestCategory', 'ingestAllCategories'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('input', updateIngestButton);
});

function showIngestResult(message, isError = false) {
    if (!ingestResult) return;
    ingestResult.textContent = message;
    ingestResult.className = `result ${isError ? 'error' : ''}`;
    ingestResult.classList.remove('hidden');
}

async function ingestFiles() {
    if (!selectedFile) return;
    const title           = document.getElementById('ingestTitle')?.value.trim();
    const authors         = document.getElementById('ingestAuthors')?.value.trim();
    const primaryCategory = document.getElementById('ingestCategory')?.value.trim();
    const allCategories   = document.getElementById('ingestAllCategories')?.value.trim() || primaryCategory;
    const url             = document.getElementById('ingestUrl')?.value.trim() || '';
    const useVision       = document.getElementById('ingestUseVision')?.checked || false;

    if (!title || !authors || !primaryCategory) {
        showIngestResult('Please fill in all required fields (Title, Authors, Category).', true);
        return;
    }

    ingestBtn.disabled = true;
    ingestProgress.classList.remove('hidden');
    progressFill.style.width = '0%';
    progressText.textContent = 'Uploading document...';
    ingestResult.classList.add('hidden');

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('title', title);
    formData.append('authors', authors);
    formData.append('primary_category', primaryCategory);
    formData.append('all_categories', allCategories);
    formData.append('use_vision', useVision);
    if (url) formData.append('url', url);

    try {
        const xhr = new XMLHttpRequest();
        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                const percent = Math.round((e.loaded / e.total) * 100);
                progressFill.style.width = percent + '%';
                progressText.textContent = `Uploading... ${percent}%`;
            }
        });
        const response = await new Promise((resolve, reject) => {
            xhr.open('POST', `${API_BASE}/api/v1/ingest`);
            xhr.setRequestHeader('Authorization', `Bearer ${authToken}`);
            xhr.onload = () => {
                try { resolve({ status: xhr.status, data: JSON.parse(xhr.responseText) }); }
                catch { reject(new Error('Invalid JSON response')); }
            };
            xhr.onerror = () => reject(new Error('Network error'));
            xhr.send(formData);
        });
        progressFill.style.width = '100%';
        progressText.textContent = 'Upload complete. Indexing in background...';
        if (response.status === 202) {
            const final = await pollIngestStatus(response.data.job_id);
            if (final.status === 'completed') {
                showIngestResult(`✓ ${final.message} — ${final.chunks_indexed} chunks indexed.`);
                selectedFile = null;
                if (fileList) fileList.innerHTML = '';
                ['ingestTitle', 'ingestAuthors', 'ingestCategory', 'ingestAllCategories', 'ingestUrl'].forEach(id => {
                    const el = document.getElementById(id);
                    if (el) el.value = '';
                });
                const visionEl = document.getElementById('ingestUseVision');
                if (visionEl) visionEl.checked = false;
            } else {
                showIngestResult(final.error || final.message || 'Ingestion failed', true);
            }
        } else {
            showIngestResult(response.data.detail || 'Ingestion failed', true);
        }
    } catch (error) {
        showIngestResult('Error: ' + error.message, true);
    } finally {
        setTimeout(() => {
            ingestProgress.classList.add('hidden');
            updateIngestButton();
        }, 1500);
    }
}

async function pollIngestStatus(jobId) {
    for (let attempt = 0; attempt < 300; attempt++) {
        try {
            const res = await fetch(`${API_BASE}/api/v1/ingest/status/${jobId}`, { headers: authHeaders() });
            const data = await res.json();
            if (data.status === 'completed' || data.status === 'failed' || data.status === 'error') {
                return data;
            }
            progressText.textContent = `Indexing... ${data.message || ''}`;
        } catch {   }
        await new Promise(resolve => setTimeout(resolve, 1500));
    }
    return { status: 'failed', error: 'Timed out waiting for indexing to finish.' };
}

if (ingestBtn) ingestBtn.addEventListener('click', ingestFiles);


const searchInput   = document.getElementById('searchInput');
const searchBtn     = document.getElementById('searchBtn');
const searchResults = document.getElementById('searchResults');

if (searchBtn) searchBtn.addEventListener('click', runSearch);
if (searchInput) searchInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') runSearch(); });

async function runSearch() {
    const query = searchInput?.value.trim();
    if (!query) return;
    const mode = document.querySelector('input[name="searchMode"]:checked')?.value || 'keyword';
    if (searchBtn) searchBtn.disabled = true;
    if (searchResults) searchResults.innerHTML = '<div class="search-loading"><div class="spinner"></div><span>Searching...</span></div>';
    try {
        let results = [];
        if (mode === 'hybrid') {
            const res = await fetch(`${API_BASE}/search/hybrid?q=${encodeURIComponent(query)}&limit=10`);
            const data = await res.json();
            if (!res.ok) {
                if (searchResults) searchResults.innerHTML = `<div class="error">${escapeHtml(data.detail || 'Search failed')}</div>`;
                return;
            }
            results = data.results || [];
        } else {
            const endpoint = mode === 'semantic' ? 'semantic' : 'keyword';
            const res  = await fetch(`${API_BASE}/search/${endpoint}?q=${encodeURIComponent(query)}&limit=10`);
            const data = await res.json();
            if (!res.ok) {
                if (searchResults) searchResults.innerHTML = `<div class="error">${escapeHtml(data.detail || 'Search failed')}</div>`;
                return;
            }
            results = data.results || [];
        }
        renderSearchResults(results);
    } catch (error) {
        if (searchResults) searchResults.innerHTML = `<div class="error">Error: ${escapeHtml(error.message)}</div>`;
    } finally {
        if (searchBtn) searchBtn.disabled = false;
    }
}

function mergeResults(kwResults, semResults) {
    const seen = new Set();
    const merged = [];
    [...kwResults, ...semResults].forEach(r => {
        const key = r.chunk_id || r.title;
        if (!seen.has(key)) { seen.add(key); merged.push(r); }
    });
    return merged;
}

function renderSearchResults(results) {
    if (!searchResults) return;
    if (results.length === 0) { searchResults.innerHTML = '<div class="no-results">No results found.</div>'; return; }
    searchResults.innerHTML = results.map(r => {
        const hasLocalPdf  = !!r.local_pdf;
        const hasSourceUrl = !!r.source_url;
        const hasPdf       = !!r.paper_id;
        const pageNum      = r.page_number || 1;
        const chunkParam   = r.chunk_id ? `?chunk_id=${encodeURIComponent(r.chunk_id)}` : '';
        let pdfUrl = null, openUrl = null, badge = '';
        if (hasLocalPdf) {
            pdfUrl = `/api/v1/pdf/${encodeURIComponent(r.paper_id)}${chunkParam}#page=${pageNum}`;
            badge = `<span class="source-page-badge">PDF <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:10px;height:10px;vertical-align:middle;"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg></span>`;
        } else if (hasSourceUrl) {
            openUrl = r.source_url;
            badge = `<span class="source-page-badge">source <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:10px;height:10px;vertical-align:middle;"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg></span>`;
        } else if (hasPdf) {
            pdfUrl = `/api/v1/pdf/${encodeURIComponent(r.paper_id)}${chunkParam}#page=${pageNum}`;
            badge = `<span class="source-page-badge">p.${pageNum} <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:10px;height:10px;vertical-align:middle;"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg></span>`;
        }
        const clickable = openUrl || pdfUrl
            ? `style="cursor:pointer;" onclick="window.open('${escapeHtml(openUrl || pdfUrl)}','_blank')" title="${openUrl ? 'Open source' : `Open PDF`}"`
            : '';
        return `
        <div class="source-item${(openUrl || pdfUrl) ? ' source-item--clickable' : ''}" ${clickable}>
            <div class="source-header">
                <span class="source-title">${escapeHtml(r.title || 'Untitled')}</span>
                <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
                    ${badge}
                    <span class="source-score">${typeof r.score === 'number' ? r.score.toFixed(3) : ''}</span>
                </div>
            </div>
            ${r.authors ? `<div class="source-meta">${escapeHtml(Array.isArray(r.authors) ? r.authors.join(', ') : r.authors)}</div>` : ''}
            <div class="source-text">${escapeHtml(r.text || '')}</div>
        </div>
    `;
    }).join('');
}


const questionInput = document.getElementById('questionInput');
const queryBtn      = document.getElementById('queryBtn');

if (questionInput) {
    questionInput.addEventListener('input', () => {
        if (queryBtn) queryBtn.disabled = !questionInput.value.trim();
        autoResizeTextarea(questionInput);
    });
    questionInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (queryBtn && !queryBtn.disabled) queryBtn.click();
        }
    });
}

function autoResizeTextarea(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}


if (typeof marked !== 'undefined') {
    marked.setOptions({ gfm: true, breaks: true });
}

function renderMarkdown(md) {
    const mathBlocks = [];
    const placeholder = (i) => `\x02MATH${i}\x03`;
    let processed = md;
    processed = processed.replace(/\\\[([\s\S]*?)\\\]/g, (_, math) => {
        const id = mathBlocks.length;
        mathBlocks.push({ display: true, math: math.trim() });
        return placeholder(id);
    });
    processed = processed.replace(/\$\$([\s\S]*?)\$\$/g, (_, math) => {
        const id = mathBlocks.length;
        mathBlocks.push({ display: true, math: math.trim() });
        return placeholder(id);
    });
    processed = processed.replace(/\\\(([\s\S]*?)\\\)/g, (_, math) => {
        const id = mathBlocks.length;
        mathBlocks.push({ display: false, math: math.trim() });
        return placeholder(id);
    });
    processed = processed.replace(/\$([^\$\n]+?)\$/g, (_, math) => {
        const id = mathBlocks.length;
        mathBlocks.push({ display: false, math: math.trim() });
        return placeholder(id);
    });
    let html;
    if (typeof marked !== 'undefined') {
        html = marked.parse(processed);
    } else {
        const div = document.createElement('div');
        div.textContent = processed;
        html = '<p>' + div.innerHTML.replace(/\n/g, '<br>') + '</p>';
    }
    html = html.replace(/\x02MATH(\d+)\x03/g, (_, idx) => {
        const block = mathBlocks[parseInt(idx)];
        if (!block) return '';
        if (typeof katex !== 'undefined') {
            try {
                return katex.renderToString(block.math, { displayMode: block.display, throwOnError: false, trust: false });
            } catch {
                return `<code class="math-error">${escapeHtml(block.math)}</code>`;
            }
        }
        return `<code>${escapeHtml(block.math)}</code>`;
    });
    return html;
}

function linkifyCitations(md, citations) {
    if (!citations || !citations.length) return md;
    return md.replace(/\[(\d+)\](?!\()/g, (match, idx) => {
        const n = parseInt(idx, 10);
        const c = citations[n - 1];
        if (!c) return match;
        const url = `/api/v1/pdf/${encodeURIComponent(c.paper_id)}?chunk_id=${encodeURIComponent(c.chunk_id)}#page=${c.page}`;
        return `[${idx}](${url})`;
    });
}

function linkifyPageRefs(md, paperId) {
    if (!paperId) return md;
    return md.replace(/\(p{1,2}\.\s*(\d+(?:\s*[-–]\s*\d+)?)\)/g, (match, body) => {
        const page = (body.match(/\d+/) || [])[0];
        if (!page) return match;
        const url = `/api/v1/pdf/${encodeURIComponent(paperId)}#page=${page}`;
        return `[(p. ${body})](${url})`;
    });
}

const ASSISTANT_AVATAR = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
    <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>
    <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>
</svg>`;

function addChatMessage(role, content) {
    if (!chatMessages) return null;
    const welcome = chatMessages.querySelector('.chat-welcome');
    if (welcome) welcome.remove();
    const msg = document.createElement('div');
    msg.className = `chat-message ${role}`;
    const row = document.createElement('div');
    row.className = 'chat-row';
    if (role === 'assistant') {
        const avatar = document.createElement('div');
        avatar.className = 'chat-avatar';
        avatar.innerHTML = ASSISTANT_AVATAR;
        row.appendChild(avatar);
    }
    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble';
    if (role === 'assistant') bubble.classList.add('prose');
    bubble.innerHTML = content;
    row.appendChild(bubble);
    msg.appendChild(row);


    if (role === 'assistant') {
        const copyBtn = document.createElement('button');
        copyBtn.className = 'chat-copy-btn';
        copyBtn.title = 'Copy response';
        copyBtn.setAttribute('aria-label', 'Copy response');
        copyBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
        copyBtn.addEventListener('click', () => {
            const text = bubble.innerText || bubble.textContent || '';
            navigator.clipboard.writeText(text).then(() => {
                copyBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>`;
                copyBtn.classList.add('copied');
                setTimeout(() => {
                    copyBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
                    copyBtn.classList.remove('copied');
                }, 2000);
            }).catch(() => {});
        });
        msg.appendChild(copyBtn);
    }

    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    updateScrollToBottom();
    return msg;
}

function addTypingIndicator() {
    if (!chatMessages) return null;
    const welcome = chatMessages.querySelector('.chat-welcome');
    if (welcome) welcome.remove();
    const msg = document.createElement('div');
    msg.className = 'chat-message assistant';
    msg.id = 'typingIndicator';
    const row = document.createElement('div');
    row.className = 'chat-row';
    const avatar = document.createElement('div');
    avatar.className = 'chat-avatar';
    avatar.innerHTML = ASSISTANT_AVATAR;
    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble chat-typing';
    bubble.innerHTML = '<span class="chat-thinking-text">Thinking</span><span class="chat-typing-dot"></span><span class="chat-typing-dot"></span><span class="chat-typing-dot"></span>';
    row.appendChild(avatar);
    row.appendChild(bubble);
    msg.appendChild(row);
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return msg;
}

function removeTypingIndicator() {
    document.getElementById('typingIndicator')?.remove();
}

function addChatError(message) {
    if (!chatMessages) return;
    const err = document.createElement('div');
    err.className = 'chat-error';
    err.textContent = message;
    chatMessages.appendChild(err);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    updateScrollToBottom();
}


const scrollToBottomBtn = document.getElementById('scrollToBottom');

function updateScrollToBottom() {
    if (!chatMessages || !scrollToBottomBtn) return;
    const distFromBottom = chatMessages.scrollHeight - chatMessages.scrollTop - chatMessages.clientHeight;
    scrollToBottomBtn.classList.toggle('hidden', distFromBottom < 80);
}

if (chatMessages) {
    chatMessages.addEventListener('scroll', updateScrollToBottom);
}
scrollToBottomBtn?.addEventListener('click', () => {
    if (chatMessages) {
        chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: 'smooth' });
    }
});

function renderChatSources(sources) {
    if (!sources || sources.length === 0) return null;
    const container = document.createElement('div');
    container.className = 'chat-sources';
    const toggle = document.createElement('div');
    toggle.className = 'chat-sources-toggle';
    toggle.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg> <span>${sources.length} source${sources.length !== 1 ? 's' : ''}</span>`;
    const list = document.createElement('div');
    list.className = 'chat-sources-list collapsed';
    sources.forEach(src => {
        const pageNum = src.page_number || 1;
        const hasLocalPdf  = !!src.local_pdf;
        const hasSourceUrl = !!src.source_url;
        const hasPdf  = !!src.paper_id;
        const chunkParam = src.anchor_chunk_id ? `?chunk_id=${encodeURIComponent(src.anchor_chunk_id)}` : '';
        const pdfUrl  = (hasLocalPdf || hasPdf) ? `/api/v1/pdf/${encodeURIComponent(src.paper_id)}${chunkParam}#page=${pageNum}` : null;
        const openUrl = (!hasLocalPdf && hasSourceUrl) ? src.source_url : null;
        const item = document.createElement('div');
        item.className = 'chat-source-item' + ((openUrl || pdfUrl) ? ' chat-source-item--clickable' : '');
        if (openUrl) {
            item.title = 'Open source';
            item.style.cursor = 'pointer';
            item.addEventListener('click', () => window.open(openUrl, '_blank'));
        } else if (pdfUrl) {
            item.title = 'Open PDF';
            item.style.cursor = 'pointer';
            item.addEventListener('click', () => window.open(pdfUrl, '_blank'));
        }
        item.innerHTML = `
            <span class="chat-source-title">${escapeHtml(src.title || 'Document')}</span>
            <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
                ${hasLocalPdf ? '<span class="source-page-badge">PDF</span>' : (openUrl ? '<span class="source-page-badge">source</span>' : (hasPdf ? `<span class="source-page-badge">p.${pageNum}</span>` : ''))}
                <span class="chat-source-score">${typeof src.matching_score === 'number' ? src.matching_score.toFixed(3) : ''}</span>
            </div>
        `;
        list.appendChild(item);
    });
    toggle.addEventListener('click', () => {
        list.classList.toggle('collapsed');
        toggle.classList.toggle('open');
    });
    container.appendChild(toggle);
    container.appendChild(list);
    return container;
}

if (queryBtn) {
    queryBtn.addEventListener('click', async () => {
        if (!activeChatId) {
            addChatError('Please select or create a chat first.');
            return;
        }
        const question = questionInput?.value.trim();
        if (!question) return;

        questionInput.value = '';
        questionInput.style.height = 'auto';
        queryBtn.disabled = true;

        addChatMessage('user', escapeHtml(question).replace(/\n/g, '<br>'));
        addTypingIndicator();

        let mdBuffer   = '';
        let sourcesData = null;
        let citationsData = null;
        let researchInfo = null;
        let assistantMsg = null;
        let bubble = null;

        try {
            const modeRadio = document.querySelector('input[name="answerMode"]:checked');
            const mode = modeRadio ? modeRadio.value : 'auto';
            const modeParam = mode === 'auto' ? '' : `&mode=${mode}`;
            const selectedModel = document.getElementById('chatModelSelect')?.value || 'default';
            const modelParam = selectedModel === 'default' ? '' : `&model=${encodeURIComponent(selectedModel)}`;
            const url = `${API_BASE}/rag/ask/stream?q=${encodeURIComponent(question)}&chat_id=${activeChatId}&limit=4&window_size=2${modeParam}${modelParam}`;
            const res = await fetch(url, { headers: { 'Authorization': `Bearer ${authToken}` } });

            if (res.status === 401) { clearSession(); showAuthOverlay(); return; }
            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.detail || `HTTP ${res.status}`);
            }

            const reader  = res.body.getReader();
            const decoder = new TextDecoder();
            let sseBuffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                sseBuffer += decoder.decode(value, { stream: true });
                const parts = sseBuffer.split('\n\n');
                sseBuffer = parts.pop();
                for (const part of parts) {
                    if (!part.trim()) continue;
                    const lines = part.split('\n');
                    let eventType = 'message';
                    let dataLine  = '';
                    for (const line of lines) {
                        if (line.startsWith('event:')) eventType = line.slice(6).trim();
                        else if (line.startsWith('data:')) dataLine = line.slice(5).trim();
                    }
                    if (!dataLine) continue;

                    if (eventType === 'sources') {
                        try { sourcesData = JSON.parse(dataLine); } catch (e) { console.error('Sources parse error', e); }
                    } else if (eventType === 'citations') {
                        try { citationsData = JSON.parse(dataLine); } catch (e) { console.error('Citations parse error', e); }
                    } else if (eventType === 'research') {
                        try {
                            researchInfo = JSON.parse(dataLine);
                            const t = document.querySelector('#typingIndicator .chat-thinking-text');
                            if (t) t.textContent = `Researching ${researchInfo.title || 'the document'}…`;
                        } catch (e) { console.error('Research parse error', e); }
                    } else if (eventType === 'token') {
                        try {
                            const token = JSON.parse(dataLine);
                            mdBuffer += token;
                            if (!assistantMsg) {
                                removeTypingIndicator();
                                assistantMsg = addChatMessage('assistant', '');
                                bubble = assistantMsg.querySelector('.chat-bubble');
                            }
                            if (bubble) {
                                bubble.innerHTML = renderMarkdown(linkifyCitations(linkifyPageRefs(mdBuffer, researchInfo?.paper_id), citationsData)) + '<span class="stream-cursor"></span>';
                                chatMessages.scrollTop = chatMessages.scrollHeight;
                            }
                        } catch (e) { console.error('Token parse error', e); }
                    } else if (eventType === 'error') {
                        removeTypingIndicator();
                        try { addChatError(JSON.parse(dataLine)); } catch { addChatError('Stream error'); }
                    } else if (eventType === 'done') {
                        removeTypingIndicator();
                        if (mdBuffer && bubble) {
                            bubble.innerHTML = renderMarkdown(linkifyCitations(linkifyPageRefs(mdBuffer, researchInfo?.paper_id), citationsData));
                            if (sourcesData && sourcesData.length > 0) {
                                const sourcesEl = renderChatSources(sourcesData);
                                if (sourcesEl) assistantMsg.appendChild(sourcesEl);
                            }
                            chatMessages.scrollTop = chatMessages.scrollHeight;
                        }
                        break;
                    }
                }
            }
        } catch (error) {
            removeTypingIndicator();
            addChatError('Error: ' + error.message);
            console.error('Stream fetch error:', error);
        } finally {
            if (queryBtn) queryBtn.disabled = !questionInput?.value.trim();
            chatMessages?.querySelectorAll('.stream-cursor').forEach(el => el.remove());
        }
    });
}


function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = String(text ?? '');
    return div.innerHTML;
}

let judgeRoundId = null;
let judgeOrder = [];
let judgeItemsByLabel = {};
let judgeTies = new Set();

const judgeInput   = document.getElementById('judgeInput');
const judgeBtn     = document.getElementById('judgeBtn');
const judgeResults = document.getElementById('judgeResults');
const judgeStatus  = document.getElementById('judgeStatus');
const judgeVoteRow = document.getElementById('judgeVoteRow');
const judgeVoteBtn = document.getElementById('judgeVoteBtn');
const judgeVoteResult = document.getElementById('judgeVoteResult');
const judgeBoard   = document.getElementById('judgeBoard');

if (judgeBtn) judgeBtn.addEventListener('click', runBlindSearch);
document.getElementById('judgeAutoBtn')?.addEventListener('click', runAutoRank);
if (judgeInput) judgeInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') runBlindSearch(); });
if (judgeVoteBtn) judgeVoteBtn.addEventListener('click', submitJudgeVote);
document.getElementById('judgeBoardBtn')?.addEventListener('click', loadLeaderboard);
document.getElementById('tabJudge')?.addEventListener('click', loadLeaderboard);

async function runBlindSearch() {
    const query = judgeInput?.value.trim();
    if (!query) return;
    const pipeline = document.getElementById('judgePipeline')?.value || 'hybrid';
    if (judgeBtn) judgeBtn.disabled = true;
    if (judgeVoteRow) judgeVoteRow.classList.add('hidden');
    if (judgeVoteResult) judgeVoteResult.classList.add('hidden');
    if (judgeResults) judgeResults.innerHTML = '<div class="search-loading"><div class="spinner"></div><span>Searching all indexes…</span></div>';
    if (judgeStatus) judgeStatus.textContent = '';
    try {
        const res = await fetch(`/blindeval/search?q=${encodeURIComponent(query)}&pipeline=${encodeURIComponent(pipeline)}&per_index=1`, { headers: authHeaders() });
        const data = await res.json();
        if (!res.ok) {
            if (judgeResults) judgeResults.innerHTML = `<div class="error">${escapeHtml(data.detail || 'Search failed')}</div>`;
            return;
        }
        judgeRoundId = data.round_id;
        judgeOrder = (data.items || []).map(i => i.label);
        judgeItemsByLabel = Object.fromEntries((data.items || []).map(i => [i.label, i]));
        judgeTies = new Set();
        renderJudgeItems(data.items || []);
        if (judgeStatus) judgeStatus.textContent = `Round #${data.round_id} · ${data.items.length} anonymous results · order best-first with ▲▼, use ⛓ to tie equals, then submit.`;
        if (judgeVoteRow) judgeVoteRow.classList.remove('hidden');
    } catch (error) {
        if (judgeResults) judgeResults.innerHTML = `<div class="error">Error: ${escapeHtml(error.message)}</div>`;
    } finally {
        if (judgeBtn) judgeBtn.disabled = false;
    }
}

function renderJudgeItems(items) {
    if (!judgeResults) return;
    const byLabel = Object.fromEntries(items.map(i => [i.label, i]));
    judgeResults.innerHTML = judgeOrder.map((label, pos) => {
        const item = byLabel[label];
        if (!item) return '';
        const pages = item.page_start === item.page_end ? `p. ${item.page_start}` : `pp. ${item.page_start}–${item.page_end}`;
        const body = item.truncated
            ? `${escapeHtml(item.snippet)}… <button class="judge-expand" data-label="${label}">show more</button><span class="judge-full hidden">${escapeHtml(item.text)}</span>`
            : escapeHtml(item.text);
        const tied = pos > 0 && judgeTies.has(label);
        return `<div class="judge-item${tied ? ' tied' : ''}" data-label="${label}">
            <div class="judge-rank">#${pos + 1}</div>
            <div class="judge-body">
                <div class="judge-head"><span class="judge-label">${escapeHtml(label)}</span><span class="judge-title">${escapeHtml(item.title || '')}</span><span class="judge-pages">${escapeHtml(pages)}</span></div>
                <div class="judge-text">${body}</div>
            </div>
            <div class="judge-controls">
                <button data-move="up" data-label="${label}" ${pos === 0 ? 'disabled' : ''} aria-label="Move up">▲</button>
                <button data-move="down" data-label="${label}" ${pos === judgeOrder.length - 1 ? 'disabled' : ''} aria-label="Move down">▼</button>
                ${pos > 0 ? `<button data-tie="${label}" class="${tied ? 'tie-on' : ''}" title="Tie with the result above">⛓</button>` : ''}
            </div>
        </div>`;
    }).join('');
    judgeResults.querySelectorAll('button[data-move]').forEach(btn => {
        btn.addEventListener('click', () => moveJudgeLabel(btn.dataset.label, btn.dataset.move));
    });
    judgeResults.querySelectorAll('button[data-tie]').forEach(btn => {
        btn.addEventListener('click', () => {
            const label = btn.dataset.tie;
            if (judgeTies.has(label)) judgeTies.delete(label);
            else judgeTies.add(label);
            renderJudgeItems(judgeOrder.map(l => judgeItemsByLabel[l]).filter(Boolean));
        });
    });
    judgeResults.querySelectorAll('.judge-expand').forEach(btn => {
        btn.addEventListener('click', () => {
            const card = btn.closest('.judge-item');
            const full = card?.querySelector('.judge-full');
            const hidden = full?.classList.toggle('hidden');
            btn.textContent = hidden ? 'show more' : 'show less';
        });
    });
}

function moveJudgeLabel(label, dir) {
    const i = judgeOrder.indexOf(label);
    const j = dir === 'up' ? i - 1 : i + 1;
    if (i < 0 || j < 0 || j >= judgeOrder.length) return;
    [judgeOrder[i], judgeOrder[j]] = [judgeOrder[j], judgeOrder[i]];
    renderJudgeItems(judgeOrder.map(l => judgeItemsByLabel[l]).filter(Boolean));
}

function buildJudgeGroups() {
    const groups = [];
    for (const label of judgeOrder) {
        if (groups.length > 0 && judgeTies.has(label)) groups[groups.length - 1].push(label);
        else groups.push([label]);
    }
    return groups;
}

async function runAutoRank() {
    const query = judgeInput?.value.trim();
    if (!query) return;
    const pipeline = document.getElementById('judgePipeline')?.value || 'hybrid';
    const judgeModel = document.getElementById('judgeModel')?.value.trim() || null;
    const btn = document.getElementById('judgeAutoBtn');
    if (btn) btn.disabled = true;
    if (judgeVoteRow) judgeVoteRow.classList.add('hidden');
    if (judgeResults) judgeResults.innerHTML = '<div class="search-loading"><div class="spinner"></div><span>LLM judge ranking…</span></div>';
    if (judgeStatus) judgeStatus.textContent = '';
    try {
        const res = await fetch('/blindeval/auto-rank', {
            method: 'POST',
            headers: authHeaders(),
            body: JSON.stringify({ query, pipeline, per_index: 1, judge_model: judgeModel }),
        });
        const data = await res.json();
        if (!res.ok) {
            if (judgeResults) judgeResults.innerHTML = `<div class="error">${escapeHtml(data.detail || 'Auto-rank failed')}</div>`;
            return;
        }
        const shown = data.ranking.map(g => g.map(escapeHtml).join(' = ')).join(' → ');
        if (judgeResults) judgeResults.innerHTML = `<div class="result"><strong>LLM judge (${escapeHtml(data.judge)}) round #${data.round_id}.</strong> Best → worst: ${shown}<br><span class="card-desc">${escapeHtml(data.reason || '')}</span></div>`;
        if (judgeStatus) judgeStatus.textContent = `Auto vote saved for round #${data.round_id}.`;
        loadLeaderboard();
    } catch (error) {
        if (judgeResults) judgeResults.innerHTML = `<div class="error">Error: ${escapeHtml(error.message)}</div>`;
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function submitJudgeVote() {
    if (!judgeRoundId || judgeOrder.length < 2) return;
    if (judgeVoteBtn) judgeVoteBtn.disabled = true;
    try {
        const res = await fetch('/blindeval/vote', {
            method: 'POST',
            headers: authHeaders(),
            body: JSON.stringify({ round_id: judgeRoundId, ranking: buildJudgeGroups() }),
        });
        const data = await res.json();
        if (!res.ok) {
            if (judgeVoteResult) {
                judgeVoteResult.textContent = data.detail || 'Vote failed';
                judgeVoteResult.classList.remove('hidden');
            }
            return;
        }
        if (judgeVoteResult) {
            const shown = data.ranking.map(g => g.map(escapeHtml).join(' = ')).join(' → ');
            judgeVoteResult.innerHTML = `<strong>Vote recorded.</strong> Best → worst: ${shown}`;
            judgeVoteResult.classList.remove('hidden');
        }
        if (judgeVoteRow) judgeVoteRow.classList.add('hidden');
        loadLeaderboard();
    } catch (error) {
        if (judgeVoteResult) {
            judgeVoteResult.textContent = `Error: ${error.message}`;
            judgeVoteResult.classList.remove('hidden');
        }
    } finally {
        if (judgeVoteBtn) judgeVoteBtn.disabled = false;
    }
}

async function loadLeaderboard() {
    if (!judgeBoard) return;
    try {
        const res = await fetch('/blindeval/leaderboard', { headers: authHeaders() });
        const data = await res.json();
        if (!res.ok || !data.entries || data.entries.length === 0) {
            judgeBoard.innerHTML = '<p class="card-desc">No votes yet — judge a query above to start the leaderboard.</p>';
            return;
        }
        judgeBoard.innerHTML = `<p class="card-desc">${data.total_votes} votes across ${data.rounds} rounds.</p>
        <table class="judge-table"><thead><tr><th>#</th><th>Index</th><th>Mean rank</th><th>Win rate</th><th>Votes</th></tr></thead><tbody>` +
        data.entries.map((e, i) => `<tr><td>${i + 1}</td><td>${escapeHtml(e.index)}</td><td>${e.mean_rank.toFixed(2)}</td><td>${(e.win_rate * 100).toFixed(0)}%</td><td>${e.votes}</td></tr>`).join('') +
        `</tbody></table>`;
    } catch (error) {
        judgeBoard.innerHTML = `<div class="error">Error: ${escapeHtml(error.message)}</div>`;
    }
}
