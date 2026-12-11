# Contrastive decoding: side by side (Qwen3.5-4B brain, Qwen3.5-0.8B as the 'generic' voice)

Engine: llama.cpp library in-process, both models side by side.

Same request, four ways of choosing words. Judge which reads best.

## Task 1

> Write a short LinkedIn post (about 120 words) announcing that our small design studio just finished its 100th client project. Thank the clients and the team.

### A. Yuna today (brain alone, normal settings)
_111 words, 8.4 tokens/s, distinct word pairs 0.98, cliches: thrilled, journey, incredible, amazing, here's to_

We are thrilled to announce that our small design studio has just completed its 100th client project! 🎉

This milestone wouldn't be possible without the trust and collaboration of our incredible clients. Thank you for believing in our vision, sharing your stories, and pushing us to innovate. Your partnership is the heartbeat of our work.

A huge shoutout to our amazing team. Every day brings new challenges and fresh ideas, but it's your creativity, resilience, and passion that make every project special. Working together has been the greatest privilege of our careers.

Here's to the next chapter of growth and creativity. Let's keep designing the future together! 🚀

#DesignStudio #Milestone #Gratitude #Teamwork #CreativeJourney

### B. Brain alone, always its top word
_99 words, 8.4 tokens/s, distinct word pairs 0.98, cliches: journey, incredible, amazing, here's to_

We just hit a major milestone: our 100th client project is complete! 🎉

This journey wouldn't be possible without the trust, creativity, and collaboration of our incredible clients. Thank you for believing in our vision and pushing us to grow. To our amazing team—thank you for your relentless hard work, passion, and the countless late nights that made these moments happen.

Every single project has been a unique learning experience that shapes who we are today. As we look ahead, we're even more excited to tackle our next challenge together. Here's to the next 100!

#DesignStudio #Milestone #Gratitude #TeamWork #CreativeJourney

### C. Contrastive, beta 0.5
_92 words, 8.5 tokens/s, distinct word pairs 1.00, cliches: journey, incredible, amazing_

We just hit a major milestone: completing our 100th client project! 🚀

What an incredible journey it has been. To our clients: thank you for trusting us with your visions. Your feedback and collaboration make every challenge exciting and every success sweeter. To my amazing team: you are the heart of this studio. Your creativity, resilience, and passion turn complex briefs into meaningful realities.

This number doesn't mark an end, but rather a fresh beginning. We can't wait to design our next 100 stories together. On to the future! 🎨✨

#DesignStudio #Milestone #Gratitude #TeamWork #CreativeJourney

### D. Contrastive, beta 1.0 (stronger)
_108 words, 8.3 tokens/s, distinct word pairs 0.98, cliches: journey, incredible, amazing, here's to_

We just hit a major milestone: completing our 100th client project! 🚀

What an incredible journey it has been for our small design studio. None of this would be possible without the trust, collaboration, and feedback from our valued clients. Thank you for challenging us to create meaningful work and believing in our vision from day one.

Equally deserving of this celebration is our amazing team. Your creativity, resilience, and late-night energy are what make magic happen every single time. To my colleagues: you are the heart of this studio.

Here's to the next century of projects and continued partnerships. Onward and upward! 🎨✨

#DesignMilestone #Gratitude #TeamWork #CreativeJourney #100Projects

## Task 2

> Write a LinkedIn post (about 120 words) sharing one honest lesson from a project of ours that failed.

### A. Yuna today (brain alone, normal settings)
_136 words, 5.0 tokens/s, distinct word pairs 1.00, cliches: none_

We recently launched a project that didn't go as planned. While the outcome was disappointing, the experience offered a powerful lesson: **ambition without clarity is just noise.**

Early on, we focused heavily on "cool features" rather than understanding the core problem our users were actually trying to solve. We assumed we knew the market needs, but we never validated them with real data. When the launch stalled, it wasn't a lack of effort; it was a misalignment of purpose.

This failure taught us that the most critical resource isn't budget or talent—it's honest feedback loops. Before writing code or building prototypes, we must ask: "Are we solving the right problem?"

We are now pivoting to build something grounded in genuine user needs. Sometimes, the best way to succeed is to learn exactly what to avoid.

### B. Brain alone, always its top word
_130 words, 8.4 tokens/s, distinct word pairs 0.99, cliches: none_

We recently launched a project that didn't quite hit the mark. It was a humbling experience, but the most valuable lesson wasn't about the technology or the timeline—it was about our initial assumptions.

We assumed our users wanted exactly what we thought they needed based on our internal data. We ignored the subtle signals in early feedback, leading to a product that felt disconnected from the real market.

This failure taught us that "we know best" is often the fastest way to fail. True innovation comes from listening to the noise, not just the signal. We are now pivoting with fresh eyes, focusing on empathy over assumptions.

To my team: failures are just data points. Let's learn, adapt, and build something that truly matters.

#ProductManagement #Failure #Learning #Innovation #StartupLife

### C. Contrastive, beta 0.5
_128 words, 8.5 tokens/s, distinct word pairs 1.00, cliches: here's to_

We recently announced the shutdown of a major project we poured our hearts into. It felt like a personal failure, but stepping back revealed a crucial truth: **ambition without early validation is a recipe for disaster.**

We assumed our internal metrics predicted market fit, ignoring the subtle signals from early users. We optimized for speed to launch rather than depth to understand. The cost wasn't just financial; it was the energy wasted chasing a ghost.

This failure taught us that "no" from the market is actually the most valuable data point we can receive. It forced us to slow down, listen better, and build with genuine user needs in mind. Failure isn't the opposite of success; it's just data collection gone wrong. Here's to learning, not just launching.

### D. Contrastive, beta 1.0 (stronger)
_126 words, 5.0 tokens/s, distinct word pairs 1.00, cliches: none_

We thought we had the perfect plan until our latest project missed its launch date entirely. In the silence after the missed deadline, one truth became clear: optimism alone cannot build a product.

Our biggest oversight was underestimating the complexity of our legacy integrations. We fell in love with the *what* we were building but ignored the *how*. We assumed technical hurdles would clear up as we went, rather than validating constraints upfront.

This failure taught us that speed matters less than realistic pacing. True innovation requires respecting reality, not just dreaming past it. Gratitude to the whole team for showing up honestly through the tough patch; their resilience turned this setback into our most valuable roadmap update so far. Onward. #ProjectManagement #Failure #Learning #GrowthMindset #TechLead

## Task 3

> Write a short LinkedIn post (about 100 words) inviting small business owners to a free online workshop on using AI tools in their daily work.

### A. Yuna today (brain alone, normal settings)
_98 words, 5.0 tokens/s, distinct word pairs 0.99, cliches: leverage, unlock, dive in_

🚀 **Unlock Your Small Business Potential with AI!**

Are you wondering how to leverage Artificial Intelligence to save time and boost productivity? Join me for a **free online workshop** designed specifically for small business owners.

We'll dive into practical strategies for integrating AI tools into your daily workflows, from automating repetitive tasks to generating creative content faster than ever before. No technical background needed—just your laptop and a curious mind!

📅 **Date:** [Insert Date]
⏰ **Time:** [Insert Time]
🔗 **Register here:** [Insert Link]

Don't miss this chance to future-proof your business. Let's build smarter together! 👇

#SmallBusiness #AI #Productivity #Workshop #Innovation

### B. Brain alone, always its top word
_94 words, 7.3 tokens/s, distinct word pairs 1.00, cliches: leverage, unlock_

Are you a small business owner feeling overwhelmed by the rise of AI? 🤖✨

You don't need to be a tech expert to leverage these powerful tools. Join me for a **free online workshop** designed specifically for you! We'll explore practical ways to integrate AI into your daily workflow, from automating repetitive tasks to generating creative content faster than ever before.

No jargon, just actionable strategies to save time and boost productivity.

📅 **Date:** [Insert Date]
⏰ **Time:** [Insert Time]
🔗 **Register here:** [Insert Link]

Let's unlock your business's potential together. See you there! #SmallBusiness #AI #Productivity #Workshop

### C. Contrastive, beta 0.5
_95 words, 8.6 tokens/s, distinct word pairs 0.99, cliches: unlock_

Unlock the power of AI to supercharge your small business today! 🚀

Join me this Thursday for a free, exclusive online workshop designed specifically for entrepreneurs and small business owners. We'll move beyond buzzwords and dive straight into practical strategies for integrating AI tools into your daily workflow.

You'll learn how to:
✨ Automate repetitive tasks to save hours each week.
✨ Generate high-quality content faster than ever before.
✨ Make data-driven decisions with ease.

Spaces are limited, so register now at [Link] to secure your spot. Let's transform how you work together! #AISmallBusiness #Productivity #Entrepreneurship #Workshop

### D. Contrastive, beta 1.0 (stronger)
_106 words, 6.6 tokens/s, distinct word pairs 0.99, cliches: game-changer, leverage, unlock_

Unlock new levels of productivity for your small business! 🚀

AI is no longer just a buzzword—it's a game-changer waiting to integrate into your daily workflow. But where do you even start?

Join me soon for a **free online workshop** designed specifically for small business owners. We'll cut through the hype and show you practical ways to leverage AI tools to automate repetitive tasks, boost content creation, and enhance customer service—all without needing to be tech experts.

Spaces are limited to ensure interactive Q&A. Click the link in my comments to reserve your spot now. Let's build smarter together! 🤖✨

#AISmallBusiness #Productivity #Entrepreneurship #Workshop

## Task 4

> Write a warm, short LinkedIn comment (about 50 words) congratulating a former colleague on her new job as head of product.

### A. Yuna today (brain alone, normal settings)
_53 words, 5.0 tokens/s, distinct word pairs 1.00, cliches: incredible, here's to_

Congratulations on your new role as Head of Product! It is such a joy to see your incredible vision take flight. Your passion for building meaningful user experiences has always been an inspiration to our team. Wishing you all the best on this exciting new chapter—here's to many more great things ahead!

### B. Brain alone, always its top word
_51 words, 5.0 tokens/s, distinct word pairs 1.00, cliches: journey, incredible, amazing_

Congratulations on your new role as Head of Product! It is such a fitting next step for someone with your incredible vision and leadership. I am so excited to see the amazing impact you will make on the team and the company. Wishing you all the best on this exciting journey!

### C. Contrastive, beta 0.5
_47 words, 5.1 tokens/s, distinct word pairs 1.00, cliches: thrilled, journey, incredible, amazing_

So thrilled to hear about your new role as Head of Product! Your strategic vision and dedication have always been inspiring to me. Wishing you incredible success as you lead this exciting journey; I know you're going to drive amazing results. Congratulations on this well-deserved promotion!

### D. Contrastive, beta 1.0 (stronger)
_49 words, 5.0 tokens/s, distinct word pairs 0.98, cliches: thrilled, incredible, here's to_

So thrilled to hear about your new role as Head of Product! Your strategic vision and collaborative spirit have always been inspirations to me. Congratulations on this well-deserved next step—I know you're going to drive incredible impact at your new company. Here's to many more successes together! 🚀

## Totals

| Variant | cliches (4 tasks) | avg distinct pairs | avg tokens/s |
|---|---|---|---|
| A. Yuna today (brain alone, normal settings) | 10 | 0.99 | 5.9 |
| B. Brain alone, always its top word | 9 | 0.99 | 7.3 |
| C. Contrastive, beta 0.5 | 9 | 1.00 | 7.7 |
| D. Contrastive, beta 1.0 (stronger) | 10 | 0.99 | 6.3 |
