% Knowledge Base: Traffic Reasoning (I-94 westbound)
%
% traffic(ID, Hour, DayOfWeek, IsHoliday, Rain, Snow, PrevVolume)
% PrevVolume = volume all'ora ID-1 (0 se non disponibile), per evitare
% leakage dal target.
% congestion_threshold/1: passata da Python, non appresa dal target.

:- dynamic(traffic/7).
:- dynamic(congestion_threshold/1).

% --- Regole di base (livello 0: lettura diretta di un fatto) ---

rush_hour(ID) :-
    traffic(ID, Hour, _, _, _, _, _),
    ((Hour >= 6, Hour =< 9) ; (Hour >= 16, Hour =< 19)).

weekend(ID) :-
    traffic(ID, _, Day, _, _, _, _),
    (Day =:= 5 ; Day =:= 6).

bad_weather(ID) :-
    traffic(ID, _, _, _, Rain, Snow, _),
    (Rain > 2.0 ; Snow > 0.0).

holiday(ID) :-
    traffic(ID, _, _, IsHoliday, _, _, _),
    IsHoliday = 1.

was_congested(ID) :-
    congestion_threshold(T),
    traffic(ID, _, _, _, _, _, PrevVolume),
    PrevVolume > T.

% --- Regola ricorsiva (livello 1) ---
% congestion_streak(ID, N): ore consecutive precedenti was_congested.

congestion_streak(ID, 0) :-
    ( \+ was_congested(ID) ; ID =< 0 ), !.
congestion_streak(ID, N) :-
    was_congested(ID),
    ID > 0,
    Prev is ID - 1,
    ( traffic(Prev, _, _, _, _, _, _)
    -> congestion_streak(Prev, N1), N is N1 + 1
    ;  N = 1
    ).

% --- Regola composta (livello 2) ---
% network_critical_point(ID): rush hour + maltempo + streak >= 2.

network_critical_point(ID) :-
    rush_hour(ID),
    bad_weather(ID),
    congestion_streak(ID, N),
    N >= 2.

% Situazione opposta, utile come baseline di confronto
favorable_situation(ID) :-
    traffic(ID, _, _, _, _, _, _),
    \+ rush_hour(ID),
    \+ bad_weather(ID),
    \+ holiday(ID),
    congestion_streak(ID, 0).
