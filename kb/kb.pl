:- dynamic(traffic/7).
:- dynamic(congestion_threshold/1).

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

network_critical_point(ID) :-
    rush_hour(ID),
    bad_weather(ID),
    congestion_streak(ID, N),
    N >= 2.

favorable_situation(ID) :-
    traffic(ID, _, _, _, _, _, _),
    \+ rush_hour(ID),
    \+ bad_weather(ID),
    \+ holiday(ID),
    congestion_streak(ID, 0).