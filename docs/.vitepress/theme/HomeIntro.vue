<template>
  <main class="home-intro">
    <section class="home-intro__profile" aria-labelledby="profile-name">
      <img
        class="home-intro__image"
        src="/image/profile.jpg"
        alt="Pu Yang standing among sandstone formations"
        width="160"
        height="160"
      />
      <h1 id="profile-name" class="home-intro__name">Pu Yang</h1>
      <p class="home-intro__role">Senior ML Research Engineer</p>
      <p class="home-intro__affiliation">
        Edison Research Center<br />
        Huawei Canada
      </p>
    </section>

    <section class="home-intro__copy" aria-labelledby="about-title">
      <h2 id="about-title">About</h2>
      <p>
        I am a Senior ML Research Engineer at the Edison Research Center, Huawei Canada.
        I work on AI security, model post-training, and efficient inference on edge devices.
      </p>
      <p>
        I lead four PhD researchers on
        <a href="/projects/data-synthesis/">controllable data synthesis</a>, developing
        style-guided post-training for diffusion language models to generate data for model
        safety training and alignment. I also develop
        <a href="/projects/ai-agents-for-security/#agent-permission-controls">permission controls for AI agents</a>.
      </p>
      <p>
        Previously, I developed
        <a href="/projects/ai-firewall/">edge AI detection models deployed in Huawei firewall products</a>,
        optimizing inference for millisecond-scale latency and lower memory use. I also designed a
        <a href="/projects/ai-agents-for-security/#multimodal-phishing-detection">multimodal phishing detection agent</a>.
      </p>
      <p>
        I received my PhD in Electrical and Computer Engineering from the University of Victoria in August 2026,
        advised by <a href="https://www.ece.uvic.ca/~cai/" target="_blank" rel="noreferrer">Prof. Lin Cai</a>.
        My doctoral research focused on
        <a href="/projects/network-architecture-for-6g-network/">mathematical modeling and protocol design for delay-guaranteed routing</a>.
      </p>
      <nav class="home-intro__links" aria-label="Profile links">
        <a href="/cv/puyang-resume.pdf?v=20261030" aria-label="CV">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6" />
            <circle cx="12" cy="12" r="2" />
            <path d="M8.5 18a3.5 3.5 0 0 1 7 0" />
          </svg>
          <span class="home-intro__link-name" aria-hidden="true">CV</span>
        </a>
        <a href="https://github.com/puyanguvic" target="_blank" rel="noreferrer" aria-label="GitHub">
          <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
            <path d="M12 .297c-6.63 0-12 5.373-12 12c0 5.303 3.438 9.8 8.205 11.385c.6.113.82-.258.82-.577c0-.285-.01-1.04-.015-2.04c-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729c1.205.084 1.838 1.236 1.838 1.236c1.07 1.835 2.809 1.305 3.495.998c.108-.776.417-1.305.76-1.605c-2.665-.3-5.466-1.332-5.466-5.93c0-1.31.465-2.38 1.235-3.22c-.135-.303-.54-1.523.105-3.176c0 0 1.005-.322 3.3 1.23c.96-.267 1.98-.399 3-.405c1.02.006 2.04.138 3 .405c2.28-1.552 3.285-1.23 3.285-1.23c.645 1.653.24 2.873.12 3.176c.765.84 1.23 1.91 1.23 3.22c0 4.61-2.805 5.625-5.475 5.92c.42.36.81 1.096.81 2.22c0 1.606-.015 2.896-.015 3.286c0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
          </svg>
          <span class="home-intro__link-name" aria-hidden="true">GitHub</span>
        </a>
        <a href="https://www.linkedin.com/in/pu-y-363909258/" target="_blank" rel="noreferrer" aria-label="LinkedIn">
          <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
            <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037c-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85c3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.06 2.06 0 0 1-2.063-2.065a2.064 2.064 0 1 1 2.063 2.065m1.782 13.019H3.555V9h3.564zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0z" />
          </svg>
          <span class="home-intro__link-name" aria-hidden="true">LinkedIn</span>
        </a>
        <a href="/publications/" aria-label="Publications">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="m2 9 10-5 10 5-10 5L2 9Zm4 2v6c4 3 8 3 12 0v-6M22 9v7" />
          </svg>
          <span class="home-intro__link-name" aria-hidden="true">Publications</span>
        </a>
      </nav>
    </section>
  </main>
</template>
