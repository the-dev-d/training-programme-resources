<script>
  import { enhance } from '$app/forms';
  import { invalidateAll } from '$app/navigation';
  import { fade } from 'svelte/transition';

  let { data } = $props();
  let loading = $state(false);

  async function next() {
    loading = true;
    await invalidateAll(); // re-runs the server load → backend → quotes
    loading = false;
  }

  const since = (d) => new Date(d).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
</script>

<main class="shell">
  <section class="card wide">
    <header>
      <div>
        <span class="tag">// signed in as</span>
        <h2>{data.user?.username ?? '—'}</h2>
      </div>
      <form method="POST" action="?/logout" use:enhance>
        <button class="ghost">Log out</button>
      </form>
    </header>

    <div class="stage">
      {#if data.error || data.quoteError}
        <p class="error">{data.error ?? data.quoteError}</p>
      {:else}
        {#key data.quote.text}
          <blockquote in:fade={{ duration: 400 }}>
            <p>{data.quote.text}</p>
            <cite>— {data.quote.author}</cite>
          </blockquote>
        {/key}
      {/if}
    </div>

    <dl>
      <div><dt>Logins</dt><dd>{data.user?.logins ?? '—'}</dd></div>
      <div><dt>Member since</dt><dd>{data.user ? since(data.user.since) : '—'}</dd></div>
      <div><dt>Backend</dt><dd>{data.backend ?? 'offline'}</dd></div>
      <div><dt>Quote svc</dt><dd>{data.quote?.servedBy ?? 'offline'}</dd></div>
    </dl>

    <button class="primary" onclick={next} disabled={loading}>
      {loading ? 'Fetching…' : 'Next quote'}
    </button>
  </section>
</main>

<style>
  header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }
  .stage {
    min-height: 180px;
    display: grid;
    align-items: center;
    margin: 32px 0;
    padding: 28px 0;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }
  blockquote { grid-area: 1 / 1; }
  blockquote p {
    font-size: clamp(20px, 3.5vw, 26px);
    font-weight: 300;
    line-height: 1.45;
    letter-spacing: -0.01em;
  }
  blockquote p::before {
    content: '“';
    display: block;
    font-size: 48px;
    line-height: 0.6;
    margin-bottom: 8px;
    background: var(--gradient);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }
  cite {
    display: block;
    margin-top: 16px;
    font: normal 13px var(--mono);
    color: var(--muted);
  }
  dl {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 24px;
  }
  dt {
    font: 10px var(--mono);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
  }
  dd {
    margin-top: 6px;
    font: 13px var(--mono);
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  @media (max-width: 560px) {
    dl { grid-template-columns: repeat(2, 1fr); }
  }
</style>
