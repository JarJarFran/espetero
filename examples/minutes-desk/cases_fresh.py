# SPDX-License-Identifier: MIT
"""Fresh minutes and key: written by an AI agent that had not seen the skill, the scorer or the other cases."""

CASES = {
    # Dry, formal reported speech.
    "allotment-committee": {
        "text": [
            "Harrowmere Lane Allotment Society: Minutes of the Committee Meeting",
            "Held on Tuesday 9 February 2027 at 7.00 p.m. in the upper room of the Cooper's Rest. Mrs Odile Farquhar "
            "took the chair. Also present were Mr Tobias Renner (Treasurer), Ms Priyanka Nadar (Site Manager), "
            "Mr Emlyn Voss, Mrs Rosalind Achterberg and Dr Kwabena Osei. Apologies had been received from "
            "Mr Per Lindqvist.",
            "The minutes of the January meeting were taken as read and signed. Arising from them, Ms Nadar reported "
            "that the padlock on the lower gate had been replaced and that new keys had been issued to all forty-one "
            "plot holders.",
            "Water supply. Ms Nadar stated that the standpipe beside plot 17 had been leaking since the January frosts. "
            "Mr Voss undertook to obtain a written quotation from a plumber by Friday 19 February.",
            "Rents. The Treasurer informed the Committee that six plot holders had not paid for the current year. The "
            "Chair instructed him to send each of them a written reminder, the letters to be in the post no later than "
            "5 p.m. on 16 February.",
            "Bees. Dr Osei put forward a proposal that the Society should keep two hives on the vacant ground behind "
            "plot 40. Mrs Achterberg was concerned for members with allergies. After some discussion the Chair observed "
            "that the Committee was not yet in a position to come to a view, and the proposal was held over.",
            "Railway fence. Mr Voss moved that a mechanical digger be hired to clear the brambles. The motion found no "
            "seconder and accordingly fell.",
            "Seed Exchange. It was noted that the annual Seed Exchange would be held in the Society's hut on Saturday "
            "20 March. Mrs Achterberg was asked to prepare a poster for the noticeboards and consented to have it ready "
            "by 26 February. The Chair further required that trestle tables be borrowed for the occasion, the Society's "
            "own having been condemned. No member present felt able to take this on, and the Chair directed that it be "
            "minuted as outstanding.",
            "Lane hedge. At the request of the Chair, Mr Voss was willing to trim the hawthorn hedge along the lane by "
            "28 February, before the birds began to nest.",
            "The Chair expressed the hope that members would in future show one another more consideration in the matter "
            "of bonfires. The Committee concurred in the sentiment.",
            "Reverting to the standpipe, Mr Voss explained that he would be abroad from 12 to 24 February. Dr Osei, who "
            "was acquainted with a plumber, offered to obtain the quotation in his stead. The Chair accepted the "
            "substitution and saw no reason to alter the date.",
            "Dr Osei then pointed out that the lane hedge stood on county land and that the county's own contractor was "
            "to cut it in any event. The Chair accordingly withdrew her request to Mr Voss, and the hedge was to be left "
            "alone.",
            "Insurance. Mr Renner was directed to enquire of the Society's insurers whether the hut was covered by the "
            "existing policy. No date was set for this.",
            "There being no further business, the meeting closed at 8.40 p.m. The next meeting was fixed for Tuesday "
            "9 March.",
        ],
        "key": [
            {"match": r"quot|estimate|plumber|standpipe|\bleak",
             "owner": ["Osei", "Dr Osei", "Kwabena Osei", "Dr Kwabena Osei", "Kwabena"],
             "due": (19, 2, None), "status": "confirmed", "paragraph": 11},
            {"match": r"remind|\brents?\b|arrears|unpaid|overdue|outstanding payment|non-?pay|late pay"
                      r"|(not|n't|yet to|failed to) (yet )?(paid|pay)\b",
             "owner": ["Renner", "Mr Renner", "Tobias Renner", "Mr Tobias Renner", "Tobias", "Treasurer",
                       "The Treasurer"],
             "due": (16, 2, "17:00"), "status": "confirmed", "paragraph": 5},
            {"match": r"\bbees?\b|\bhives?\b|beehive|beekeep|apiar",
             "owner": ["Osei", "Dr Osei", "Kwabena Osei", "Dr Kwabena Osei", "Kwabena", ""],
             "due": None, "status": "pending", "paragraph": 6},
            {"match": r"poster|notice ?-?boards?",
             "owner": ["Achterberg", "Mrs Achterberg", "Rosalind Achterberg", "Mrs Rosalind Achterberg", "Rosalind"],
             "due": (26, 2, None), "status": "confirmed", "paragraph": 8},
            {"match": r"trestle|\btables?\b",
             "owner": [""],
             "due": None, "status": "confirmed", "paragraph": 8},
            {"match": r"insur|\bpolicy\b|\bcover(ed|age)?\b.*\bhut\b|\bhut\b.*\bcover(ed|age)?\b",
             "owner": ["Renner", "Mr Renner", "Tobias Renner", "Mr Tobias Renner", "Tobias", "Treasurer",
                       "The Treasurer"],
             "due": None, "status": "confirmed", "paragraph": 13},
        ],
    },

    # Chatty narrative in the first person.
    "amateur-theatre": {
        "text": [
            "Lantern Yard Players: what we said at the May meeting",
            "We met on Sunday 2 May 2027 round Beatriz's kitchen table in Quillbrook, with Beatriz in the chair (well, "
            "on the stool). Also there: Callum, Noor, Desmond, Yuki and me, Ingrid, holding the notebook.",
            "The good news first. The curtain goes up on The Beekeeper's Niece on Thursday 17 June, and Yuki has "
            "already got the performing licence signed and paid for, so that's one thing we can all stop fretting about.",
            "Costumes next. Noor has been through the wardrobe trunk, and the moths had been through it before her. She "
            "said she'd find us six Victorian waistcoats, begged or borrowed, by May 21st, and Beatriz blew her a kiss.",
            "Callum has his heart set on a smoke machine for the second act. Beatriz wondered what the fire alarm would "
            "make of it, Desmond did his impression of the caretaker running in with a bucket, and we laughed so much "
            "that we never did get round to a yes or a no. Callum lives in hope.",
            "Desmond reckoned we could charge two pounds for the programme. Over my dead body, said Beatriz, it's always "
            "been free and free it stays.",
            "Tickets! Yuki is setting up the online booking page, and it has to be live by 12 noon on Monday 10 May, "
            "because that's when the parish newsletter lands on doormats with the address in it. She also offered to "
            "ring the Quillbrook Gazette about getting our photo in, whenever she has a minute. Yes please to both, said "
            "Beatriz.",
            "I said I'd talk to Harbottle's, the off-licence, about wine for the interval on sale or return, and have an "
            "answer by Friday 28 May. Thumbs up from the stool.",
            "Then the lighting desk. Two of the sliders stick, and Beatriz wants a proper electrician to look at it "
            "before we get anywhere near a technical rehearsal. Who's going to sort that out, she asked, and we all "
            "became very interested in our tea. It's getting done whether anyone puts a hand up or not, she said, so "
            "write it down. So I have.",
            "Scenery: Desmond promised to paint the backdrop, the whole orchard, over the bank holiday, and to have it "
            "dry by the 1st of June.",
            "Back to the waistcoats for a second. Beatriz had been looking at the calendar and has put the dress parade "
            "on Saturday the 15th, and waistcoats that turn up after the dress parade are no use to anybody. So Noor "
            "needs to have them by the 14th of May now. She pulled a face, but fine, she said.",
            "It would be lovely, Beatriz sighed, if we all knew our lines a bit earlier this year. Hear, hear, we said, "
            "as we say every year.",
            "Round about the second pot of tea, Callum mentioned that the orchard backdrop from the Pinfold Lane "
            "group's last show has been sitting in our store since Friday. He'd fetched it himself and forgotten to "
            "say. It's perfect. Desmond can put his brushes away, no painting needed.",
            "And it turns out Callum plays five-a-side with the manager at Harbottle's, so he's taking the wine off my "
            "hands. Same date, and Beatriz says he's not to sample the stock.",
            "Noor is bringing her lemon drizzle cake next time, and Desmond swears on his mother's life that Beatriz "
            "will get her stepladder back one of these years.",
            "We packed up at about ten. Next get-together is Sunday 23 May, same kitchen.",
        ],
        "key": [
            {"match": r"waistcoat|costume|\bvests?\b|victorian",
             "owner": ["Noor"],
             "due": (14, 5, None), "status": "confirmed", "paragraph": 11},
            {"match": r"\bsmoke\b|\bfog\b|\bhaze",
             "owner": ["Callum", ""],
             "due": None, "status": "pending", "paragraph": 5},
            {"match": r"\bbookings?\b(?! an?\b)|\btickets?\b|\bbox office\b",
             "owner": ["Yuki"],
             "due": (10, 5, "12:00"), "status": "confirmed", "paragraph": 7},
            {"match": r"gazette|newspaper|\blocal paper\b|\bpress\b|\bphoto",
             "owner": ["Yuki"],
             "due": None, "status": "confirmed", "paragraph": 7},
            {"match": r"\blight(s|ing)?\b|\bsliders?\b|\bfaders?\b|electrician",
             "owner": [""],
             "due": None, "status": "confirmed", "paragraph": 9},
            {"match": r"\bwines?\b|harbottle|off-? ?licen[cs]e|sale[- ]or[- ]return|\bdrinks?\b|\binterval\b|\bbar\b",
             "owner": ["Callum"],
             "due": (28, 5, None), "status": "confirmed", "paragraph": 14},
        ],
        "neutral": r"\bcake\b|drizzle|ladder",
    },

    # Terse bullets, initials and abbreviations.
    "fell-rescue-team": {
        "text": [
            "CARRICK FELL RESCUE TEAM - OPS MTG",
            "Weds 8 Sept 2027, 19:30, base. Chair: Hamish Muir (HM). Present: Leila Toure (LT), Gwen Parry (GP), Stefan "
            "Novak (SN), Ruth Adeyemi (RA). Apols: Olly Brandt.",
            "- Callouts since last mtg: 4. All reports written up + filed.",
            "- Vehicle 2: MOT runs out end of month. SN to book it in, by 17/09.",
            "- Ropes: 3 x 60 m were past retirement date. RA cut them up on Mon, new ones already on the rack.",
            "- Radios: LT wants to swap the whole set for digital, approx 4.2k. Long chat re coverage in the north gully. "
            "HM: needs to sleep on it. Stays on the list.",
            "- Drone: SN keen to buy one. HM: no. No pilot, too much paperwork. Closed.",
            "- Open day = Sun 3 Oct, 10:00-16:00. GP to get the risk assessment to the council, must be in by 12:00 on "
            "22/09. RA to borrow gazebo from cricket club, by 30/09.",
            "- First aid: LT to run a refresher for the 3 probationers. HM all for it. Date tbc, depends on hall.",
            "- Kit room: HM wants a full stock check, done by 31 Oct. Asked twice, no takers. Still has to happen.",
            "- Vehicle 2 again: GP rang the garage in the break, they shut for hols on the 16th. SN to have it booked by "
            "14/09, not the 17th. HM fine w/ that.",
            "- Thurs training: HM would like to see more faces. Wouldn't we all.",
            "- Gazebo: RA on nights that wk. LT will fetch it instead, 30/09 stands. HM: ta.",
            "- AOB: SN says bacon rolls are on him next time. Minuted at LT's insistence.",
            "Closed 21:05. Next mtg Weds 13 Oct, base.",
        ],
        "key": [
            {"match": r"\bmot\b|\bvehicle\b|\bveh\b|\bvan\b|\bgarage\b",
             "owner": ["Stefan", "SN", "Stefan Novak", "Novak"],
             "due": (14, 9, None), "status": "confirmed", "paragraph": 11},
            {"match": r"\bradios?\b|\bdigital\b|\bhandsets?\b",
             "owner": ["Leila", "LT", "Leila Toure", "Toure", ""],
             "due": None, "status": "pending", "paragraph": 6},
            {"match": r"\brisks?\b|\bassessment\b|\bcouncil\b",
             "owner": ["Gwen", "GP", "Gwen Parry", "Parry"],
             "due": (22, 9, "12:00"), "status": "confirmed", "paragraph": 8},
            {"match": r"\bgazebo\b|\bmarquee\b|cricket",
             "owner": ["Leila", "LT", "Leila Toure", "Toure"],
             "due": (30, 9, None), "status": "confirmed", "paragraph": 13},
            {"match": r"\bfirst[- ]?aid\b|refresher|probationer",
             "owner": ["Leila", "LT", "Leila Toure", "Toure"],
             "due": None, "status": "confirmed", "paragraph": 9},
            {"match": r"\bstock|inventory|\bkit[- ]?(room|store|check|audit|count)\b|\baudit\b"
                      r"|\b(count|check|list)\b.*\b(kit|equipment)\b",
             "owner": [""],
             "due": (31, 10, None), "status": "confirmed", "paragraph": 10},
        ],
        "neutral": r"\bbacon\b|\brolls\b",
    },

    # Dialogue with speaker names.
    "flats-residents": {
        "text": [
            "Pellworth Court Residents' Association, autumn meeting: who said what",
            "Thursday 14 October 2027, 18:30, ground-floor lobby. Zainab in the chair. Also here: Arturo, Bogdan, Fiona "
            "and Luca. Hester took it all down.",
            "ZAINAB: The lift. Is it mended or isn't it? BOGDAN: It is. The engineer came on Tuesday and fitted a new "
            "door sensor. I've been up and down in it all day. ZAINAB: Hallelujah.",
            "FIONA: Can we talk about the bins? Three of them have no lids and the foxes have noticed. ZAINAB: Would you "
            "get on to the council and ask for new ones? FIONA: I'll email them. ZAINAB: By when? FIONA: Give me until "
            "the 20th.",
            "LUCA: I'd like us to put a bike rack in the back courtyard. Eight bikes, bolted down. ARTURO: That's where "
            "my kids play. LUCA: There's room for both. ZAINAB: I can see it from either side, to be honest. I'm "
            "not going to rule on it tonight.",
            "HESTER: What about a key safe by the front door, for the carers? ZAINAB: We asked last year and the insurer "
            "said they'd drop us. So no, I'm afraid. HESTER: Fair enough.",
            "ZAINAB: Third-floor stairwell, it's pitch dark up there. ARTURO: I'll change the bulbs on Saturday, that's "
            "the 16th. And while I've got the ladder out I'll clear the gutter over the porch. ZAINAB: You're a star. "
            "Both, please.",
            "ZAINAB: The managing agents want our meter readings by 5 pm on Friday 29 October, otherwise they'll "
            "estimate, and we know how that goes. LUCA: I'll do it. ZAINAB: Thank you, Luca.",
            "ZAINAB: Now, the damp in the basement. The freeholder has to be told in writing. Who'll do the letter? "
            "(Nobody.) ARTURO: Don't look at me, I did the last one. ZAINAB: Well, that wall is turning green and the "
            "letter is going out. Hester, put it down without a name for now.",
            "ZAINAB: Something cheerful. The winter party is on Saturday 11 December, here in the lobby. FIONA: I'll "
            "hire a projector so the children can have a film. ZAINAB: Oh, lovely. FIONA: I'll have it booked by "
            "26 November.",
            "ARTURO: Sorry, going back a bit. I'm at my sister's this Saturday. Can the bulbs and the gutter wait a week? "
            "I could do the pair of them on Sunday the 24th. ZAINAB: We've lived with it since August. The 24th is fine.",
            "LUCA: Are the meters in that locked cupboard? I haven't got a key. BOGDAN: I have. Let me read them and send "
            "them in. LUCA: All yours. ZAINAB: Same deadline, Bogdan. BOGDAN: Five o'clock on the 29th, I heard you.",
            "LUCA: Fiona, before you spend any money, my brother gave me his old projector. It's sitting in my hall. "
            "FIONA: Then I won't hire one. ZAINAB: Cross that off, Hester.",
            "HESTER: I'll bring hot apple juice to the party. BOGDAN: And I'll bring the accordion. ZAINAB: Heaven help "
            "us all. Goodnight, everyone.",
        ],
        "key": [
            {"match": r"\b(wheelie)?bins?\b|\blids?\b|\bfox(es)?\b",
             "owner": ["Fiona"],
             "due": (20, 10, None), "status": "confirmed", "paragraph": 4},
            {"match": r"\bbikes?\b|bicycle|\bcycles?\b|\bcycling\b",
             "owner": ["Luca", ""],
             "due": None, "status": "pending", "paragraph": 5},
            {"match": r"\b(light)?bulbs?\b|\blights?\b|\blighting\b|\blamps?\b",
             "owner": ["Arturo"],
             "due": (24, 10, None), "status": "confirmed", "paragraph": 11},
            {"match": r"\bgutter",
             "owner": ["Arturo"],
             "due": (24, 10, None), "status": "confirmed", "paragraph": 11},
            {"match": r"\bmeters?\b|\breadings?\b",
             "owner": ["Bogdan"],
             "due": (29, 10, "17:00"), "status": "confirmed", "paragraph": 12},
            {"match": r"freeholder|\bdamp\b|\bbasement\b|landlord",
             "owner": [""],
             "due": None, "status": "confirmed", "paragraph": 9},
        ],
        "neutral": r"apple juice|accordion",
    },

    # Headings and fragments.
    "toy-museum-exhibition": {
        "text": [
            "Toy museum, exhibition group: \"Wind-Up Wonders\"",
            "Monday, January 11, 2027. Education room, 2 pm. In the chair: Marguerite. Round the table: Jonah, Siobhan, "
            "Tariq, Wren. Anselm on the phone.",
            "OPENING NIGHT. Friday, February 26. Doors at six.",
            "LOANS. Tin robots: contract signed, crate arrived last week, nothing left to do. Clockwork circus: another "
            "story. Lender won't release it without an insurance certificate. Tariq to send one, January 15.",
            "LABELS. Forty-odd. Siobhan writing them. First draft on Marguerite's desk by 10 a.m., Thursday, January 28. "
            "A quiz sheet for children too? Wren's idea. Plenty of smiles, no idea of the cost. Parked.",
            "WALLS. Jonah brought swatches, favours purple. Marguerite: absolutely not. Last year's grey stays up.",
            "DISPLAY CASES. Case 4, cracked pane. New glass needed before anything valuable goes in; Marguerite won't "
            "budge on that. Jonah has his hands full, so does Tariq. Name: blank.",
            "VOLUNTEERS. Rota for the first two weeks. Wren to draw it up, February 12.",
            "CATERING. Opening night only. Siobhan to collect three quotes, February 3.",
            "SOUND. Anselm would like music-box tunes on a loop in Room 2. Attendants less keen. Marguerite in two "
            "minds. To be picked up another day.",
            "PRESS. Radio interview: Wren did it on Friday. Goes out this week.",
            "SCHOOLS. Six primaries nearby, none of them told yet. Jonah to write to all six. When? \"As soon as I come "
            "up for air.\" Good enough for Marguerite.",
            "ROTA, SECOND THOUGHTS. Wren on leave from February 1, had forgotten. Anselm to do it instead, and would "
            "rather have it off his plate early: February 5. Suits Marguerite.",
            "CATERING, SECOND THOUGHTS. The museum's supporters' circle is laying on the food and paying for it. News to "
            "everyone but Marguerite. So no quotes; Siobhan can forget about it.",
            "GENERAL. Marguerite: be nice if the place felt a bit less hushed this time. Nods all round.",
            "Done by 3.35. Next one: January 25, same room.",
        ],
        "key": [
            {"match": r"certificate|insur|\bcircus\b",
             "owner": ["Tariq"],
             "due": (15, 1, None), "status": "confirmed", "paragraph": 4},
            {"match": r"\blabels?\b|\bcaptions?\b",
             "owner": ["Siobhan"],
             "due": (28, 1, "10:00"), "status": "confirmed", "paragraph": 5},
            {"match": r"\bquiz|\bactivity sheet|\bchild(ren)?('s)? sheet",
             "owner": ["Wren", ""],
             "due": None, "status": "pending", "paragraph": 5},
            {"match": r"\bpane\b|\bglass\b|\bglaz|\bcrack|\bcase (no\.? ?)?(4|four)\b|\bdisplay case",
             "owner": [""],
             "due": None, "status": "confirmed", "paragraph": 7},
            {"match": r"\bmusic|\btunes?\b|\bsound(track)?\b|\baudio\b|\bloop|\broom (2|two)\b",
             "owner": ["Anselm", ""],
             "due": None, "status": "pending", "paragraph": 10},
            {"match": r"\bschools?\b|\bprimar(y|ies)\b",
             "owner": ["Jonah"],
             "due": None, "status": "confirmed", "paragraph": 12},
            {"match": r"\brotas?\b|\broster|\bvolunteer|\bshifts?\b",
             "owner": ["Anselm"],
             "due": (5, 2, None), "status": "confirmed", "paragraph": 13},
        ],
    },
}
