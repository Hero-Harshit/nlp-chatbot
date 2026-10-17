/**
 * SupportSphere AI - Interactive Client Logic
 * Safe DOM manipulation, state management, and API communication.
 */

(function () {
  'use strict';

  // --- STATE & IDENTIFIERS ---
  const SESSION_KEY = 'supportsphere_session_id';

  function getOrCreateSessionId() {
    let sid = sessionStorage.getItem(SESSION_KEY);
    if (!sid) {
      sid = 'sess-' + ([1e7] + -1e3 + -4e3 + -8e3 + -1e11).replace(/[018]/g, c =>
        (c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (c / 4)))).toString(16)
      );
      sessionStorage.setItem(SESSION_KEY, sid);
    }
    return sid;
  }

  let sessionId = getOrCreateSessionId();

  // --- DOM ELEMENTS ---
  const chatMessages = document.getElementById('chatMessages');
  const chatForm = document.getElementById('chatForm');
  const messageInput = document.getElementById('messageInput');
  const sendBtn = document.getElementById('sendBtn');
  const charCounter = document.getElementById('charCounter');
  const typingIndicator = document.getElementById('typingIndicator');
  const suggestionsContainer = document.getElementById('suggestionsContainer');
  const resetChatBtn = document.getElementById('resetChatBtn');

  // Modals
  const demoOrdersModal = document.getElementById('demoOrdersModal');
  const viewDemoDataBtn = document.getElementById('viewDemoDataBtn');
  const closeDemoModalBtn = document.getElementById('closeDemoModalBtn');
  const closeDemoFooterBtn = document.getElementById('closeDemoFooterBtn');

  const ticketModal = document.getElementById('ticketModal');
  const openTicketBtn = document.getElementById('openTicketBtn');
  const closeTicketModalBtn = document.getElementById('closeTicketModalBtn');
  const cancelTicketBtn = document.getElementById('cancelTicketBtn');
  const ticketForm = document.getElementById('ticketForm');
  const ticketAlert = document.getElementById('ticketAlert');
  const submitTicketBtn = document.getElementById('submitTicketBtn');

  // --- FORMATTING HELPERS ---

  function formatTime(date = new Date()) {
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  // Set initial welcome time
  const initialTimeEl = document.getElementById('initialTime');
  if (initialTimeEl) {
    initialTimeEl.textContent = formatTime();
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  // --- SAFE MESSAGE RENDERING (XSS-FREE) ---

  function appendMessage(sender, text, timestamp = new Date()) {
    const row = document.createElement('article');
    row.className = `message-row ${sender}`;

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.setAttribute('aria-hidden', 'true');
    avatar.textContent = sender === 'assistant' ? 'AI' : 'You';

    const content = document.createElement('div');
    content.className = 'message-content';

    const meta = document.createElement('header');
    meta.className = 'message-meta';

    const nameSpan = document.createElement('span');
    nameSpan.className = 'sender-name';
    nameSpan.textContent = sender === 'assistant' ? 'NovaCart Assistant' : 'You';

    const timeEl = document.createElement('time');
    timeEl.className = 'message-time';
    timeEl.textContent = formatTime(timestamp);

    meta.appendChild(nameSpan);
    meta.appendChild(timeEl);

    const body = document.createElement('div');
    body.className = 'message-body';

    // Parse plain text with line breaks and bullet lines safely
    const lines = text.split('\n');
    let currentList = null;

    lines.forEach(line => {
      const trimmed = line.trim();
      if (trimmed.startsWith('• ') || trimmed.startsWith('- ')) {
        if (!currentList) {
          currentList = document.createElement('ul');
          body.appendChild(currentList);
        }
        const li = document.createElement('li');
        li.textContent = trimmed.substring(2);
        currentList.appendChild(li);
      } else {
        currentList = null;
        if (trimmed.length > 0) {
          const p = document.createElement('p');
          p.textContent = line;
          body.appendChild(p);
        }
      }
    });

    content.appendChild(meta);
    content.appendChild(body);

    row.appendChild(avatar);
    row.appendChild(content);

    chatMessages.appendChild(row);
    scrollToBottom();
  }

  // --- UPDATE SUGGESTED QUICK REPLIES ---

  function updateSuggestions(suggestions) {
    suggestionsContainer.innerHTML = '';
    if (!suggestions || !Array.isArray(suggestions) || suggestions.length === 0) {
      return;
    }

    suggestions.forEach(text => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip-btn';
      btn.textContent = text;
      btn.setAttribute('data-text', text);
      btn.addEventListener('click', () => {
        handleSendMessage(text);
      });
      suggestionsContainer.appendChild(btn);
    });
  }

  // --- SEND MESSAGE HANDLER ---

  async function handleSendMessage(messageText) {
    if (!messageText || typeof messageText !== 'string') return;
    const cleanText = messageText.trim();
    if (!cleanText) return;

    // Display user message in UI
    appendMessage('user', cleanText);

    // Clear input
    messageInput.value = '';
    updateCharCounter();

    // Set loading state
    setLoadingState(true);

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        body: JSON.stringify({
          message: cleanText,
          session_id: sessionId
        })
      });

      if (!response.ok) {
        throw new Error(`Server returned status ${response.status}`);
      }

      const data = await response.json();

      // Display assistant response
      appendMessage('assistant', data.reply || 'Thank you. I have received your message.');

      // Update quick reply suggestions
      if (data.suggested_replies) {
        updateSuggestions(data.suggested_replies);
      }

      // Check if workflow triggers ticket modal
      if (data.action === 'open_ticket_modal') {
        openModal(ticketModal);
      }

    } catch (err) {
      console.error('Chat error:', err);
      appendMessage(
        'assistant',
        '⚠️ An error occurred while communicating with the assistant service. Please check your connection and try again.'
      );
    } finally {
      setLoadingState(false);
      messageInput.focus();
    }
  }

  function setLoadingState(isLoading) {
    if (isLoading) {
      typingIndicator.style.display = 'flex';
      sendBtn.disabled = true;
      messageInput.disabled = true;
    } else {
      typingIndicator.style.display = 'none';
      sendBtn.disabled = false;
      messageInput.disabled = false;
    }
    scrollToBottom();
  }

  function updateCharCounter() {
    const len = messageInput.value.length;
    charCounter.textContent = `${len}/1000`;
  }

  // --- EVENT LISTENERS FOR CHAT ---

  chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    handleSendMessage(messageInput.value);
  });

  messageInput.addEventListener('input', updateCharCounter);

  // Suggested chip click delegation for initial chips
  suggestionsContainer.addEventListener('click', (e) => {
    const chip = e.target.closest('.chip-btn');
    if (chip && chip.dataset.text) {
      handleSendMessage(chip.dataset.text);
    }
  });

  // Reset Chat button
  resetChatBtn.addEventListener('click', async () => {
    try {
      await fetch('/api/chat/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId })
      });
    } catch (e) {
      console.warn('Could not reset session on backend:', e);
    }

    // Refresh session ID
    sessionId = 'sess-' + Math.random().toString(36).substring(2, 12);
    sessionStorage.setItem(SESSION_KEY, sessionId);

    // Clear messages except initial welcome
    chatMessages.innerHTML = '';
    appendMessage(
      'assistant',
      'Fresh conversation started! Welcome back to NovaCart Support. How can I help you today?'
    );

    // Reset default suggestions
    updateSuggestions([
      'Where is my order?',
      'What is your return policy?',
      'How long does delivery take?',
      'What payment methods are accepted?',
      'I want to cancel my order',
      'I need to contact customer support'
    ]);
  });

  // --- MODAL CONTROLS ---

  function openModal(modalEl) {
    if (modalEl && typeof modalEl.showModal === 'function') {
      modalEl.showModal();
    }
  }

  function closeModal(modalEl) {
    if (modalEl && typeof modalEl.close === 'function') {
      modalEl.close();
    }
  }

  // Demo Orders Modal
  viewDemoDataBtn.addEventListener('click', () => openModal(demoOrdersModal));
  closeDemoModalBtn.addEventListener('click', () => closeModal(demoOrdersModal));
  closeDemoFooterBtn.addEventListener('click', () => closeModal(demoOrdersModal));

  // Quick Action buttons inside Demo Orders modal
  demoOrdersModal.addEventListener('click', (e) => {
    const btn = e.target.closest('.use-order-btn');
    if (btn && btn.dataset.query) {
      closeModal(demoOrdersModal);
      handleSendMessage(btn.dataset.query);
    }
  });

  // Ticket Modal
  openTicketBtn.addEventListener('click', () => {
    clearTicketAlert();
    openModal(ticketModal);
  });
  closeTicketModalBtn.addEventListener('click', () => closeModal(ticketModal));
  cancelTicketBtn.addEventListener('click', () => closeModal(ticketModal));

  // --- TICKET FORM SUBMISSION ---

  function clearTicketAlert() {
    ticketAlert.style.display = 'none';
    ticketAlert.className = 'alert-box';
    ticketAlert.textContent = '';
    // Clear errors
    document.querySelectorAll('.field-error').forEach(el => el.textContent = '');
  }

  ticketForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearTicketAlert();

    const name = document.getElementById('ticketName').value.trim();
    const email = document.getElementById('ticketEmail').value.trim();
    const category = document.getElementById('ticketCategory').value;
    const orderRef = document.getElementById('ticketOrderRef').value.trim();
    const subject = document.getElementById('ticketSubject').value.trim();
    const message = document.getElementById('ticketMessage').value.trim();
    const ack = document.getElementById('ticketDisclaimerAck').checked;

    let hasError = false;

    if (!name || name.length < 2) {
      document.getElementById('nameError').textContent = 'Please enter your name (min 2 characters).';
      hasError = true;
    }

    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    if (!email || !emailRegex.test(email)) {
      document.getElementById('emailError').textContent = 'Please enter a valid email address.';
      hasError = true;
    }

    if (!subject || subject.length < 3) {
      document.getElementById('subjectError').textContent = 'Subject must be at least 3 characters.';
      hasError = true;
    }

    if (!message || message.length < 5) {
      document.getElementById('messageError').textContent = 'Message details must be at least 5 characters.';
      hasError = true;
    }

    if (!ack) {
      document.getElementById('ackError').textContent = 'You must acknowledge the demonstration data terms.';
      hasError = true;
    }

    if (hasError) return;

    submitTicketBtn.disabled = true;

    try {
      const response = await fetch('/api/tickets', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        body: JSON.stringify({
          customer_name: name,
          email: email,
          category: category,
          order_reference: orderRef || null,
          subject: subject,
          message: message,
          demo_disclaimer_accepted: ack
        })
      });

      const resData = await response.json();

      if (!response.ok) {
        throw new Error(resData.message || 'Failed to submit ticket');
      }

      ticketAlert.className = 'alert-box alert-success';
      ticketAlert.textContent = `✅ Support Ticket ${resData.ticket.ticket_id} created successfully in local SQLite!`;
      ticketAlert.style.display = 'block';

      // Append confirmation into main chat
      appendMessage(
        'assistant',
        `✅ Your support ticket has been submitted to our local demo queue:\n• Ticket ID: ${resData.ticket.ticket_id}\n• Subject: ${resData.ticket.subject}\n• Category: ${resData.ticket.category}\n\nOur team will review your simulated request.`
      );

      ticketForm.reset();

      setTimeout(() => {
        closeModal(ticketModal);
        clearTicketAlert();
      }, 2500);

    } catch (err) {
      ticketAlert.className = 'alert-box alert-error';
      ticketAlert.textContent = err.message || 'An error occurred submitting the ticket.';
      ticketAlert.style.display = 'block';
    } finally {
      submitTicketBtn.disabled = false;
    }
  });

})();
