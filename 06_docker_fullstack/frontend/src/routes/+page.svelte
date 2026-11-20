<script>
  import { enhance } from '$app/forms';

  let { form } = $props();
  let mode = $state('login');
  let pending = $state(false);
</script>

<main class="shell">
  <section class="card">
    <span class="tag">// devquotes</span>
    <h1>{mode === 'login' ? 'Welcome back' : 'Create account'}</h1>
    <p class="muted">Authenticate to receive wisdom from the quote service.</p>

    <div class="tabs">
      <button type="button" class:active={mode === 'login'} onclick={() => (mode = 'login')}>Sign in</button>
      <button type="button" class:active={mode === 'register'} onclick={() => (mode = 'register')}>Register</button>
      <span class="indicator" class:right={mode === 'register'}></span>
    </div>

    <form
      method="POST"
      action={`?/${mode}`}
      use:enhance={() => {
        pending = true;
        return async ({ update }) => {
          await update();
          pending = false;
        };
      }}
    >
      <div>
        <label for="username">Username</label>
        <input id="username" name="username" autocomplete="username" value={form?.username ?? ''} required />
      </div>
      <div>
        <label for="password">Password</label>
        <input
          id="password"
          name="password"
          type="password"
          autocomplete={mode === 'login' ? 'current-password' : 'new-password'}
          required
        />
      </div>

      {#if form?.error}
        <p class="error">{form.error}</p>
      {/if}

      <button class="primary" disabled={pending}>
        {pending ? 'Connecting…' : mode === 'login' ? 'Sign in' : 'Create account'}
      </button>
    </form>
  </section>
</main>

<style>
  .tabs {
    position: relative;
    display: grid;
    grid-template-columns: 1fr 1fr;
    margin: 28px 0 24px;
    padding: 4px;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--input-bg);
  }
  .tabs button {
    position: relative;
    z-index: 1;
    padding: 9px;
    background: none;
    color: var(--muted);
  }
  .tabs button.active { color: var(--text); }
  .indicator {
    position: absolute;
    top: 4px;
    bottom: 4px;
    left: 4px;
    width: calc(50% - 4px);
    border-radius: 9px;
    background: var(--raised);
    border: 1px solid var(--border);
    transition: transform 0.3s cubic-bezier(0.2, 0.8, 0.2, 1);
  }
  .indicator.right { transform: translateX(100%); }
  form { display: grid; gap: 18px; }
</style>
