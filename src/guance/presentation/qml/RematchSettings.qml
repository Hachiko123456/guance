import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Pane {
    id: card
    objectName: "rematchSettings"
    required property QtObject session
    required property bool liveMode
    readonly property var info: session ? session.snapshot : ({})
    readonly property bool capturing: !!session && liveMode && info.available === true && info.running === true
    readonly property bool armed: !!session && info.enabled === true
    readonly property bool recovering: !armed && info.reserved > 0
    readonly property bool hasTerms: info.room_ready === true && typeof info.room === "string"
                                     && info.room.trim().length > 0 && validNumber(info.ticket)
                                     && validNumber(info.cap) && info.cap > 0
                                     && validNumber(info.base_score) && info.base_score > 0
    readonly property bool hasVersion: typeof info.room_token === "string" && info.room_token.length > 0
    readonly property bool canReview: visible && capturing && !armed && hasTerms && hasVersion
                                      && info.can_arm !== false && validCount && validTime
    readonly property bool validCount: !countMode.checked || (countField.acceptableInput
                                       && Number(countField.text) >= 1 && Number(countField.text) <= 2147483647)
    readonly property bool validTime: timeField.text === "" || /^([01]\d|2[0-3]):[0-5]\d$/.test(timeField.text)

    padding: width < 420 ? 12 : 18
    font.family: Theme.family
    font.pixelSize: 13
    palette.text: Theme.ink
    palette.windowText: Theme.ink
    palette.buttonText: Theme.ink
    palette.base: Theme.inset
    palette.button: Theme.panel
    palette.highlight: Theme.accent
    palette.placeholderText: Theme.muted
    background: Rectangle { color: Theme.panel; radius: 14; border.color: Theme.line }

    component BodyText: Text {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        font.family: Theme.family
        font.pixelSize: 13
        color: Theme.ink
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }

    function validNumber(value) {
        return Number.isSafeInteger(value) && value >= 0
    }

    function termsText(terms) {
        return terms.room + "\n每局门票 " + terms.ticket + " 豆　·　底分 " + terms.base_score
               + "\n单局输赢封顶 " + terms.cap + " 豆"
    }

    function planText(offer) {
        let lines = []
        if (offer.mode === "count") {
            lines.push("当前局之后再续 " + offer.count + " 局。")
            const total = offer.ticket * offer.count
            if (Number.isSafeInteger(total))
                lines.push("额外门票最多 " + total + " 豆。")
        } else {
            lines.push("持续到我停止，每续一局收取一次门票。")
        }
        if (offer.deadline)
            lines.push("下次到达本地时间 " + offer.deadline + " 时截止，到时打完当前局。"
                       + "若今天已到该时刻，截止时间顺延至明天。")
        if (offer.recovering)
            lines.push("上次续局仍待确认。新计划从本次开启起计数。")
        return lines.join("") + "\n仅在该场的实时结算页点击「再来一局」。"
    }

    function openReview() {
        if (!canReview || review.visible)
            return
        review.invalidated = false
        review.offer = {
            session: session, token: info.room_token, room: info.room, ticket: info.ticket,
            cap: info.cap, base_score: info.base_score, mode: countMode.checked ? "count" : "continuous",
            count: countMode.checked ? Number(countField.text) : 0, deadline: timeField.text,
            recovering: recovering
        }
        review.open()
    }

    contentItem: ColumnLayout {
        spacing: 7
        RowLayout {
            Layout.fillWidth: true
            BodyText { text: "连续对局"; font.pixelSize: 15; font.bold: true }
            ActionButton {
                objectName: "rematchRefreshButton"
                text: "读取场次"
                subtle: true
                implicitHeight: 30
                enabled: card.capturing && !card.armed && !card.recovering
                onClicked: card.session.refresh_room()
            }
        }
        BodyText {
            objectName: "rematchRoomHint"
            visible: !card.armed && (!card.capturing || !card.hasTerms || !card.hasVersion || card.recovering)
            color: Theme.muted
            text: !card.session || card.info.available !== true ? "当前无法使用连续对局。"
                  : card.recovering ? "上次续局仍待确认。采集启动并核验到同场不同的新发牌后，可重新核对并开启。"
                  : "先开始采集，停在游戏候场页后点「读取场次」。"
        }
        BodyText {
            objectName: "rematchRoomTerms"
            visible: card.hasTerms && (card.capturing || card.armed)
            text: visible ? card.termsText(card.info) : ""
            lineHeight: 1.18
        }
        BodyText {
            objectName: "rematchSessionMessage"
            text: card.info.message || ""
            visible: text.length > 0
            color: Theme.muted
            font.pixelSize: 12
        }
        RowLayout {
            visible: !card.armed
            spacing: 10
            RadioButton {
                id: countMode
                objectName: "rematchCountMode"
                text: "再续 N 局"
                checked: true
            }
            RadioButton {
                objectName: "rematchContinuousMode"
                text: "持续到我停止"
            }
        }
        RowLayout {
            visible: !card.armed
            spacing: 7
            BodyText { text: "局数"; visible: countMode.checked; Layout.fillWidth: false }
            TextField {
                id: countField
                objectName: "rematchCountInput"
                Accessible.name: "当前局之后的续局数"
                visible: countMode.checked
                text: "1"
                Layout.preferredWidth: 55
                selectByMouse: true
                maximumLength: 10
                inputMethodHints: Qt.ImhDigitsOnly
                validator: RegularExpressionValidator { regularExpression: /[0-9]{1,10}/ }
            }
            BodyText { text: "本地截止"; Layout.fillWidth: false }
            TextField {
                id: timeField
                objectName: "rematchDeadlineInput"
                Accessible.name: "可选的本地截止时间，格式 HH:mm"
                placeholderText: "HH:mm（可选）"
                Layout.preferredWidth: 116
                selectByMouse: true
                inputMethodHints: Qt.ImhTime
            }
        }
        BodyText {
            visible: !card.armed && (!card.validCount || !card.validTime)
            color: Theme.danger
            text: !card.validCount ? "请输入有效的正整数局数。" : "截止时间请用 24 小时制，例如 21:30。"
        }
        ActionButton {
            objectName: "rematchReviewButton"
            visible: !card.armed
            enabled: card.canReview
            text: "核对并开启本次续局"
            primary: true
            onClicked: card.openReview()
        }
        ActionButton {
            objectName: "rematchSettingsStopButton"
            visible: card.armed
            text: "本局后停止"
            onClicked: card.session.stop()
        }
    }

    Popup {
        id: review
        objectName: "rematchConfirmDialog"
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(430, parent ? parent.width - 16 : 430)
        height: Math.min(implicitHeight, parent ? parent.height - 16 : implicitHeight)
        padding: 14
        modal: true
        focus: true
        closePolicy: Popup.CloseOnEscape
        background: Rectangle { color: Theme.panel; radius: 12; border.color: Theme.line }
        property var offer: null
        property bool invalidated: false
        readonly property bool matches: !!offer && card.canReview && card.session === offer.session
                                        && card.info.room_token === offer.token && card.info.room === offer.room
                                        && card.info.ticket === offer.ticket && card.info.cap === offer.cap
                                        && card.info.base_score === offer.base_score
                                        && card.recovering === offer.recovering
        onMatchesChanged: {
            if (visible && offer && !matches)
                invalidated = true
        }
        onOpened: cancel.forceActiveFocus()
        onClosed: offer = null

        contentItem: ColumnLayout {
            spacing: 9
            BodyText { text: "确认本次连续对局"; font.bold: true; font.pixelSize: 17 }
            ScrollView {
                id: reviewScroll
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 0
                Layout.preferredHeight: details.implicitHeight
                contentWidth: availableWidth
                clip: true
                ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                ColumnLayout {
                    id: details
                    width: Math.max(0, reviewScroll.availableWidth - 10)
                    spacing: 6
                    BodyText {
                        objectName: "rematchConfirmTerms"
                        text: review.offer ? card.termsText(review.offer) : ""
                        font.bold: true
                    }
                    BodyText {
                        objectName: "rematchConfirmPlan"
                        text: review.offer ? card.planText(review.offer) : ""
                    }
                }
            }
            BodyText {
                objectName: "rematchConfirmChanged"
                visible: review.invalidated
                color: Theme.danger
                text: "场次或采集状态已变更，请返回重新核对。"
            }
            RowLayout {
                Layout.alignment: Qt.AlignRight
                ActionButton {
                    id: cancel
                    objectName: "rematchCancelButton"
                    text: "返回"
                    onClicked: review.close()
                }
                ActionButton {
                    objectName: "rematchConfirmButton"
                    text: "确认本次开启"
                    primary: true
                    enabled: review.visible && review.matches && !review.invalidated
                    onClicked: {
                        if (!enabled)
                            return
                        const offer = review.offer
                        review.offer = null
                        review.close()
                        offer.session.arm(offer.mode, offer.count, offer.deadline, offer.token)
                    }
                }
            }
        }
    }
}
