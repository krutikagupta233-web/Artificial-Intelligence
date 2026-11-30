// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileList = document.getElementById('fileList');
const processBtn = document.getElementById('processBtn');
const questionInput = document.getElementById('questionInput');
const sendButton = document.getElementById('sendButton');
const chatForm = document.getElementById('chatForm');
const chatMessages = document.getElementById('chatMessages');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingMessage = document.getElementById('loadingMessage');
const sessionInfo = document.getElementById('sessionInfo');
const sessionIdElement = document.getElementById('sessionId');
const docCountElement = document.getElementById('docCount');
const newSessionBtn = document.getElementById('newSessionBtn');
const toast = document.getElementById('toast');
const toastMessage = document.getElementById('toastMessage');
const statusIndicator = document.getElementById('statusIndicator');

// State
let selectedFiles = [];
let currentSessionId = null;
let isProcessing = false;

// Constants
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB
const ALLOWED_TYPES = ['.pdf', '.docx', '.xlsx', '.xls'];

// Event Listeners
uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = 'var(--primary-color)';
    uploadArea.style.background = 'rgba(124, 58, 237, 0.1)';
});

uploadArea.addEventListener('dragleave', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.2)';
    uploadArea.style.background = 'rgba(255, 255, 255, 0.1)';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.2)';
    uploadArea.style.background = 'rgba(255, 255, 255, 0.1)';
    
    const files = Array.from(e.dataTransfer.files);
    handleFileSelection(files);
});

fileInput.addEventListener('change', (e) => {
    const files = Array.from(e.target.files);
    handleFileSelection(files);
});

processBtn.addEventListener('click', processDocuments);

chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!questionInput.value.trim() || !currentSessionId || isProcessing) return;
    
    const question = questionInput.value.trim();
    questionInput.value = '';
    await sendQuestion(question);
});

newSessionBtn.addEventListener('click', resetSession);

// Functions
function handleFileSelection(files) {
    // Validate files
    const validFiles = files.filter(file => {
        const extension = '.' + file.name.split('.').pop().toLowerCase();
        if (!ALLOWED_TYPES.includes(extension)) {
            showToast(`File type not supported: ${file.name}`, 'error');
            return false;
        }
        if (file.size > MAX_FILE_SIZE) {
            showToast(`File too large (max 10MB): ${file.name}`, 'error');
            return false;
        }
        return true;
    });
    
    // Check for duplicates
    validFiles.forEach(file => {
        if (!selectedFiles.some(f => f.name === file.name && f.size === file.size)) {
            selectedFiles.push(file);
        }
    });
    
    updateFileList();
}

function updateFileList() {
    if (selectedFiles.length === 0) {
        fileList.innerHTML = '';
        processBtn.disabled = true;
        return;
    }
    
    fileList.innerHTML = selectedFiles.map((file, index) => {
        const size = (file.size / 1024).toFixed(1);
        const icon = getFileIcon(file.name);
        return `
            <div class="file-item">
                <i class="fas ${icon}"></i>
                <span class="file-name">${file.name}</span>
                <span class="file-size">${size} KB</span>
                <i class="fas fa-times remove-file" onclick="removeFile(${index})"></i>
            </div>
        `;
    }).join('');
    
    processBtn.disabled = false;
}

function getFileIcon(filename) {
    const extension = filename.split('.').pop().toLowerCase();
    switch(extension) {
        case 'pdf': return 'fa-file-pdf';
        case 'docx': return 'fa-file-word';
        case 'xlsx':
        case 'xls': return 'fa-file-excel';
        default: return 'fa-file';
    }
}

window.removeFile = (index) => {
    selectedFiles.splice(index, 1);
    updateFileList();
    fileInput.value = '';
};

async function processDocuments() {
    if (selectedFiles.length === 0) return;
    
    showLoading('Processing documents...');
    
    const formData = new FormData();
    selectedFiles.forEach(file => {
        formData.append('files', file);
    });
    
    try {
        const response = await fetch('http://localhost:8000/upload', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Upload failed');
        }
        
        const data = await response.json();
        currentSessionId = data.session_id;
        
        // Update UI
        sessionInfo.style.display = 'block';
        sessionIdElement.textContent = `Session: ${data.session_id.substring(0, 8)}...`;
        docCountElement.textContent = `Documents: ${data.documents_processed}`;
        
        questionInput.disabled = false;
        sendButton.disabled = false;
        statusIndicator.textContent = 'Ready to answer questions';
        
        // Clear file list
        selectedFiles = [];
        updateFileList();
        
        showToast('Documents processed successfully!', 'success');
        
        // Add system message
        addMessage('system', `Processed ${data.documents_processed} document chunks. You can now ask questions!`);
        
    } catch (error) {
        console.error('Upload error:', error);
        showToast('Error processing documents', 'error');
        statusIndicator.textContent = 'Upload failed. Please try again.';
    } finally {
        hideLoading();
    }
}

async function sendQuestion(question) {
    isProcessing = true;
    
    // Add user message
    addMessage('user', question);
    
    showLoading('Thinking...');
    
    try {
        const response = await fetch('http://localhost:8000/query', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                question: question,
                session_id: currentSessionId
            })
        });
        
        if (!response.ok) {
            throw new Error('Query failed');
        }
        
        const data = await response.json();
        
        // Add bot response with sources
        addMessage('bot', data.answer, data.sources);
        
    } catch (error) {
        console.error('Query error:', error);
        addMessage('bot', 'Sorry, I encountered an error processing your question. Please try again.');
        showToast('Error getting answer', 'error');
    } finally {
        isProcessing = false;
        hideLoading();
    }
}

function addMessage(role, content, sources = []) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role === 'user' ? 'user' : ''}`;
    
    const icon = role === 'user' ? 'fa-user' : (role === 'system' ? 'fa-cog' : 'fa-robot');
    
    let sourcesHtml = '';
    if (sources && sources.length > 0) {
        sourcesHtml = `
            <details class="sources">
                <summary>Sources (${sources.length})</summary>
                <div class="sources-content">
                    ${sources.map(source => `
                        <div class="source-item">
                            <p>${source.content}</p>
                            <div class="source-meta">
                                From: ${source.metadata.source || 'Unknown'}
                                ${source.metadata.sheet ? ` - Sheet: ${source.metadata.sheet}` : ''}
                            </div>
                        </div>
                    `).join('')}
                </div>
            </details>
        `;
    }
    
    messageDiv.innerHTML = `
        <div class="message-icon">
            <i class="fas ${icon}"></i>
        </div>
        <div class="message-content">
            <p>${content}</p>
            ${sourcesHtml}
        </div>
    `;
    
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function resetSession() {
    if (currentSessionId && confirm('Start a new session? Current session data will be lost.')) {
        // Clear session
        currentSessionId = null;
        sessionInfo.style.display = 'none';
        questionInput.disabled = true;
        sendButton.disabled = true;
        
        // Clear chat
        chatMessages.innerHTML = `
            <div class="message welcome-message">
                <div class="message-icon">
                    <i class="fas fa-robot"></i>
                </div>
                <div class="message-content">
                    <p>Hello! I'm your RAG assistant powered by Google's Gemini AI.</p>
                    <p>Upload your documents (PDF, DOCX, or Excel files) and I'll help you answer questions about their content.</p>
                    <div class="example-questions">
                        <p><strong>Example questions:</strong></p>
                        <ul>
                            <li>"What is the main topic of the document?"</li>
                            <li>"Summarize the key points"</li>
                            <li>"Find information about [specific topic]"</li>
                        </ul>
                    </div>
                </div>
            </div>
        `;
        
        statusIndicator.textContent = 'Please upload documents to begin';
        showToast('Session reset', 'info');
    }
}

function showLoading(message) {
    loadingMessage.textContent = message;
    loadingOverlay.classList.add('active');
}

function hideLoading() {
    loadingOverlay.classList.remove('active');
}

function showToast(message, type = 'success') {
    toastMessage.textContent = message;
    toast.classList.add('show');
    
    // Change icon color based on type
    const icon = toast.querySelector('i');
    if (type === 'error') {
        icon.style.color = '#EF4444';
    } else if (type === 'success') {
        icon.style.color = 'var(--secondary-color)';
    } else {
        icon.style.color = '#3B82F6';
    }
    
    setTimeout(() => {
        toast.classList.remove('show');
    }, 3000);
}

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && loadingOverlay.classList.contains('active')) {
        hideLoading();
    }
});

// Check server connection on load
async function checkServerConnection() {
    try {
        const response = await fetch('http://localhost:8000/');
        if (response.ok) {
            console.log('Server connected');
        } else {
            showToast('Cannot connect to server', 'error');
        }
    } catch (error) {
        console.error('Server connection error:', error);
        showToast('Server is not running', 'error');
        statusIndicator.textContent = 'Server offline. Please start the backend.';
    }
}

// Initialize
checkServerConnection();