const walkthrough = document.querySelector('.process-walk')
if (walkthrough) {
  const buttons = [...walkthrough.querySelectorAll('.process-controls button')]
  const descriptions = walkthrough.querySelectorAll('.process-copy p')
  const image = walkthrough.querySelector('.process-view > img')
  const hands = walkthrough.querySelector('.hand-marks')
  const floor = walkthrough.querySelector('.floor-guide')
  let request = 0

  buttons.forEach((button, index) => {
    button.addEventListener('click', async () => {
      const current = ++request
      const next = new Image()
      next.src = button.dataset.image
      await next.decode()
      if (request !== current) return
      buttons.forEach((item, i) => {
        item.setAttribute('aria-pressed', String(i === index))
        descriptions[i].hidden = i !== index
      })
      image.src = button.dataset.image
      image.alt = button.dataset.alt
      hands.toggleAttribute('hidden', index !== 1)
      floor.toggleAttribute('hidden', index !== 3)
    })
  })
}
