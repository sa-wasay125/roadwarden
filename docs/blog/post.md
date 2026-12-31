# 1,334 false alarms, then 1: building a traffic camera that knows when to stay quiet

*What I learned building RoadWarden, a traffic-violation detector that runs on an ordinary CPU.*

Finding a motorcycle in a picture is the easy part. The hard part is being sure enough to accuse someone.

I started RoadWarden after seeing hackathon projects that spot helmets and count riders on video. They look great in a demo. But a box that flickers for two frames can become a fine in someone's letterbox. So I built mine around one question: **how sure are we, really?**

## One frame is not evidence

The simplest detector works like this: if a car's box is past the line while the light is red, flag it. I built that version first, as a baseline, and ran it on 36 minutes of simulated traffic at a busy junction.

It raised **1,334 false alarms**, for 238 real offences.

Boxes shake. Cars stop with their bumper on the line. A person walking past a scooter looks like a passenger. Each of these fools a rule that trusts single frames.

RoadWarden collects evidence instead. Every frame adds a little for or against, weighted by how confident the detector was, until the total is strong enough to decide. It is a method from 1940s quality control, called a sequential probability ratio test. Clear cases take a few frames. Unclear ones wait.

On the same traffic: all 238 offences found, **1 false alarm**.

![F1 score when each part of RoadWarden is switched off](../assets/ablation.png)

Then I switched off one part at a time to see what mattered. The clever statistics helped, cutting false alarms from 7 to 1. But two plain ideas did far more: a small safety margin at the stop line, and letting each person belong to only one bike. Remove either, and about 145 false alarms come back.

## Reading my own mistakes fixed more than tuning did

An earlier version made 22 false alarms on that test. Instead of adjusting numbers, I checked each kind of error on separate practice clips:

- A braking car that vanished for a moment looked as if it was *reversing* when it came back.
- A bike and its own rider could swap identities.
- A vehicle that got a new ID also got a second ticket.

These were bugs, not bad settings. Fixing them took 22 down to 2, and a new tracker later took it to 1.

## Check your data before you trust your score

The number-plate dataset I used comes with its own training and test parts. But 1,513 photos appear in more than one part, as edited copies. A model tested that way is partly being asked about pictures it has already seen.

So I grouped every copy with its original before splitting. I did the same for helmets, where photos taken in a burst look almost identical. My scores are less flattering than they could be, and I trust them more.

## "I don't know" is a feature

A wrong plate is worse than no plate, because it blames someone who wasn't there.

RoadWarden reads a plate in many frames and compares the readings. If they disagree, it says *unread* and leaves it to a person. On 300 computer-drawn plates, the usual approach of trusting the most confident frame got **65** vehicles wrong. Voting and abstaining got **none** wrong. The price is that it reads a few less: 71% of plates correctly, against 76%.

Real plates are harder. On 110 real Indian plates, with only one photo of each, it read 84 right, 1 wrong, and left 25 unread.

## A second opinion that isn't allowed to decide

Detectors miss a child squeezed between two adults. So I added a small vision-language model that looks at each motorcycle again and can suggest a case.

On 70 held-out photos, triple riding found went from 7 to **16 of 20**. False alarms went up as well, from 6 to 12 of 50. That is acceptable only because a person reviews everything. I tried the same trick on helmets and it made things slightly worse, so it is switched off there.

## Choosing parts you can actually give away

My first version used a popular detector whose licence (AGPL) puts conditions on anyone who builds on it. I replaced it with one that has a permissive licence. It turned out to be better too: on 150 photos neither had seen, motorcycles found went from 76% to **93%**.

It wasn't free. The new one is slower, about 17 frames per second against 24 to 29 on the same machine.

## What I have not proved

This matters more than any number above.

- **There is no real-road accuracy yet.** The false-alarm results come from a simulator that I wrote myself. They show the logic holds up under noise, not that it works at your junction.
- The detector and helmet results are on real photos, but taken at street level, not from a pole.
- Tiny, distant heads are still a weak spot for the helmet check.

The tool that will measure real video is ready. Next I need to record and label clips.

## Try it

- **[Test every feature in your browser](https://sa-wasay125.github.io/roadwarden/)**: run the full test, or give it a photo or video. Nothing is uploaded.
- **[Read the code](https://github.com/sa-wasay125/roadwarden)**.
- **[Test your own rules](https://github.com/sa-wasay125/roadwarden/tree/main/dataset)** on the same 36 minutes of traffic. I'd like to see someone beat it.
